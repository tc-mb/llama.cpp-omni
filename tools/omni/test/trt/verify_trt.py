#!/usr/bin/env python3
"""GGUF (C++) vs TRT (Python) vision encoder precision verification.

Usage:
  python verify_trt.py --gguf vision.gguf --plan vision.plan --image test.jpg
  python verify_trt.py --gguf vision.gguf --plan vision.plan --image test.jpg --dump-bin ./build/bin/llama-omni-dump-vision-emb
"""
import argparse
import os
import struct
import subprocess
import sys

import numpy as np
import tensorrt as trt
from cuda.bindings import driver

PS, NQ, RD = 14, 64, 4096


def main():
    p = argparse.ArgumentParser(description="GGUF vs TRT vision encoder precision check")
    p.add_argument("--gguf", required=True, help="Path to vision GGUF model")
    p.add_argument("--plan", required=True, help="Path to TRT engine (.plan)")
    p.add_argument("--image", required=True, help="Path to test image (JPEG)")
    p.add_argument("--dump-bin", default=None, help="Path to llama-omni-dump-vision-emb binary")
    p.add_argument("--no-torch-ref", action="store_true",
                   help="Skip the fp32 PyTorch reference (much faster, but then only ggml vs TRT)")
    p.add_argument("--torch-device", default="cpu",
                   help="Device for the fp32 reference model (default: cpu)")
    args = p.parse_args()

    # Auto-find dump binary if not specified
    dump_bin = args.dump_bin
    if not dump_bin:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        # script lives in tools/omni/test/trt, so the repo root is four levels up
        repo_root = os.path.normpath(os.path.join(script_dir, "../../../.."))
        candidates = [
            os.path.join(repo_root, "build4/bin/llama-omni-dump-vision-emb"),
            os.path.join(repo_root, "build/bin/llama-omni-dump-vision-emb"),
        ]
        for c in candidates:
            if os.path.isfile(c):
                dump_bin = c
                break
    if not dump_bin:
        p.error("cannot find llama-omni-dump-vision-emb; specify --dump-bin")

    # --- 1. GGUF dump ---
    proc = subprocess.run([dump_bin, args.gguf, args.image],
                          capture_output=True, timeout=60)
    data = proc.stdout
    H, W = struct.unpack_from("<II", data, 0)
    n_pixels = 3 * H * W
    prep = np.frombuffer(data, offset=8, count=n_pixels, dtype=np.float32).copy()
    gguf_emb = np.frombuffer(data, offset=8 + n_pixels * 4,
                             count=NQ * RD, dtype=np.float32).copy()
    print(f"GGUF: {H}x{W} -> {gguf_emb.size} floats, L2={float(np.linalg.norm(gguf_emb)):.3f}")

    # --- 2. Build patch-layout pixel_values (exact patch count, no padding) ---
    pos_w, pos_h = W // PS, H // PS
    n_pos = pos_w * pos_h
    nx = n_pos * PS
    ny = PS
    inp_raw = np.zeros((3, ny, nx), dtype=np.float32)
    # vision_image_f32 stores interleaved RGB (H, W, 3), not planar
    prep_3d = prep.reshape(H, W, 3).transpose(2, 0, 1)

    patch_idx = 0
    for i in range(0, H, PS):
        for j in range(0, W, PS):
            for pi in range(PS):
                for pj in range(PS):
                    inp_raw[:, pi, patch_idx * PS + pj] = prep_3d[:, i + pi, j + pj]
            patch_idx += 1
    assert patch_idx == n_pos, (patch_idx, n_pos)

    # --- 3. position_ids ---
    positions = np.zeros(n_pos, dtype=np.int32)
    bucket_h = [int(np.floor(70.0 * i / pos_h)) for i in range(pos_h)]
    bucket_w = [int(np.floor(70.0 * i / pos_w)) for i in range(pos_w)]
    for i in range(pos_h):
        for j in range(pos_w):
            positions[i * pos_w + j] = bucket_h[i] * 70 + bucket_w[j]

    # --- 4. pos_embed_2d ---
    def get_2d_sincos(ed, gh, gw):
        gm = np.meshgrid(np.arange(gw, dtype=np.float32),
                         np.arange(gh, dtype=np.float32))
        def g1d(d, pos):
            omega = np.arange(d // 2, dtype=np.float32) / (d / 2)
            omega = 1.0 / 10000**omega
            out = np.einsum("hw,d->hwd", pos, omega)
            return np.concatenate([np.sin(out), np.cos(out)], axis=-1)
        return np.concatenate([g1d(ed // 2, gm[0]), g1d(ed // 2, gm[1])], axis=-1)

    pe = get_2d_sincos(RD, pos_h, pos_w).reshape(n_pos, RD)
    pos_embed = np.zeros(n_pos * RD, dtype=np.float32)
    for i in range(n_pos):
        pos_embed[i * RD:(i + 1) * RD] = pe[i]

    inp_4d = inp_raw.reshape(1, 3, ny, nx)
    pid_2d = positions.reshape(1, -1)
    pe_3d = pos_embed.reshape(1, n_pos, RD)

    # --- 5. fp32 PyTorch reference ---
    # Computed before TensorRT touches the device: importing torch after the
    # TRT/CUDA context exists is fragile, and this reference is plain math.
    torch_emb = None
    if not args.no_torch_ref:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "../../convert/trt"))
        from convert_vpm_trt import build_encoder, load_weights
        import torch
        model = build_encoder(load_weights(args.gguf)).to(args.torch_device)
        with torch.no_grad():
            torch_emb = model(torch.from_numpy(inp_4d).to(args.torch_device),
                              torch.from_numpy(pid_2d.copy()).to(args.torch_device),
                              torch.from_numpy(pe_3d).to(args.torch_device)).flatten().cpu().numpy()
        print(f"PT  (fp32 {args.torch_device}): {torch_emb.size} floats, "
              f"L2={float(np.linalg.norm(torch_emb)):.3f}", flush=True)

    # --- 6. TRT inference ---
    driver.cuInit(0)
    # Primary context: TensorRT creates its own streams/events on it, so a private
    # context makes engine teardown fail (segfault) once we destroy it.
    _, cu_dev = driver.cuDeviceGet(0)
    _, cu_ctx = driver.cuDevicePrimaryCtxRetain(cu_dev)
    driver.cuCtxSetCurrent(cu_ctx)

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    with open(args.plan, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    ec = engine.create_execution_context()

    print(f"TRT: {n_pos} patches ({pos_w}x{pos_h})")
    for name, shape in (("pixel_values", inp_4d.shape),
                        ("position_ids", pid_2d.shape),
                        ("pos_embed_2d", pe_3d.shape)):
        assert ec.set_input_shape(name, shape), f"set_input_shape({name}, {shape}) failed"

    _, d_in = driver.cuMemAlloc(inp_4d.nbytes)
    _, d_pid = driver.cuMemAlloc(pid_2d.nbytes)
    _, d_pe = driver.cuMemAlloc(pe_3d.nbytes)
    _, d_out = driver.cuMemAlloc(NQ * RD * 4)

    driver.cuMemcpyHtoD(d_in, inp_4d.ctypes.data, inp_4d.nbytes)
    driver.cuMemcpyHtoD(d_pid, pid_2d.ctypes.data, pid_2d.nbytes)
    driver.cuMemcpyHtoD(d_pe, pe_3d.ctypes.data, pe_3d.nbytes)

    ec.set_tensor_address("pixel_values", d_in)
    ec.set_tensor_address("position_ids", d_pid)
    ec.set_tensor_address("pos_embed_2d", d_pe)
    ec.set_tensor_address("f", d_out)

    _, stream = driver.cuStreamCreate(0)
    ec.execute_async_v3(stream)
    driver.cuStreamSynchronize(stream)

    trt_emb = np.empty(NQ * RD, dtype=np.float32)
    driver.cuMemcpyDtoH(trt_emb.ctypes.data, d_out, NQ * RD * 4)

    driver.cuMemFree(d_in)
    driver.cuMemFree(d_pid)
    driver.cuMemFree(d_pe)
    driver.cuMemFree(d_out)
    driver.cuStreamDestroy(stream)
    # Release TRT objects while their context is still current; the primary context
    # is reclaimed by the runtime at exit.
    del ec
    del engine
    del runtime
    driver.cuDevicePrimaryCtxRelease(cu_dev)

    # --- 7. Compare ---
    # The C++ (ggml) and TRT numbers are both approximations, so the fp32
    # reference above says which one drifted, not just that they differ.
    def metrics(a, b):
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        rel = float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-12))
        return cos, rel

    print(f"\n{'=' * 70}")
    print(f"  GGUF vs TRT precision")
    print(f"{'=' * 70}")
    cos, rel = metrics(gguf_emb, trt_emb)
    cos_gt = cos
    print(f"  GGUF vs TRT          cos={cos:.7f}  rel={rel:.5f}")

    if torch_emb is not None:
        for label, emb in (("GGUF (ggml)", gguf_emb), ("TRT  (engine)", trt_emb)):
            cos, rel = metrics(torch_emb, emb)
            print(f"  PT-fp32 vs {label}  cos={cos:.7f}  rel={rel:.5f}")
        print("  (rel = ||a-b|| / ||PT-fp32||, so lower is better)")

    diff = np.abs(gguf_emb - trt_emb)
    mae = float(np.mean(diff))
    print(f"  GGUF L2:             {float(np.linalg.norm(gguf_emb)):.3f}")
    print(f"  TRT  L2:             {float(np.linalg.norm(trt_emb)):.3f}")
    print(f"  MAE(gguf,trt):       {mae:.8f}")
    print(f"  GGUF[:4] = {[float(x) for x in gguf_emb[:4]]}")
    print(f"  TRT [:4] = {[float(x) for x in trt_emb[:4]]}")

    sd = np.sort(diff)
    for q in [50, 90, 95, 99, 100]:
        idx = min(int(len(sd) * q / 100), len(sd) - 1)
        print(f"  p{q} AE:              {float(sd[idx]):.8f}")

    if cos_gt > 0.999:
        print(f"\n  PASS (ggml vs trt cos={cos_gt:.6f} > 0.999)")
    elif cos_gt > 0.99:
        print(f"\n  MARGINAL (ggml vs trt cos={cos_gt:.6f} > 0.99)")
    else:
        print(f"\n  FAIL (ggml vs trt cos={cos_gt:.6f} < 0.99)")


if __name__ == "__main__":
    main()
