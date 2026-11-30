#!/usr/bin/env python3
"""Export VisionEncoder (ViT + Resampler) from GGUF to TensorRT engine.

Loads weights from a GGUF vision model, builds a PyTorch model with three
inputs (pixel_values, position_ids, pos_embed_2d), exports it to ONNX,
then compiles a FP16 TensorRT engine.

Usage:
  python vit.py --gguf vision.gguf --plan vision.plan
  GGUF_PATH=vision.gguf PLAN_PATH=vision.plan python vit.py  # alternate
"""

import argparse
import os
import sys
import time
import numpy as np
import onnx
import tensorrt as trt
import torch
import torch.nn as nn
import torch.nn.functional as F

# Add the repo root to sys.path so gguf-py is importable
_script_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.normpath(os.path.join(_script_dir, "../../../.."))
sys.path.insert(0, os.path.join(_repo_root, "gguf-py"))
from gguf import GGUFReader, GGMLQuantizationType


# ---- Model constants (shared with the precision tooling) ----
PS = 14            # patch_size
D, FF = 1152, 4304 # hidden_size, intermediate_size
VIT_NH, NL = 16, 27  # num_attention_heads, num_hidden_layers
VIT_DH = D // VIT_NH
RD, NQ = 4096, 64  # resampler embed_dim, num_queries
RS_NH = 32         # resampler heads
RS_DH = RD // RS_NH
EP = 1e-6          # layer_norm eps


def load_weights(gguf_path):
    """Load every GGUF tensor into a name -> fp32 torch tensor dict."""
    reader = GGUFReader(gguf_path)

    def load_tensor(t):
        # gguf-py exposes `t.shape` in ggml (ne0-first) order, but `t.data` is already
        # reshaped to the mirror order, i.e. the usual torch layout:
        #   linear  -> [out_features, in_features]
        #   conv2d  -> [out_channels, in_channels, kh, kw]
        #   lookup  -> [n_rows, n_embd]
        # Reshaping the raw bytes with `t.shape` instead would silently transpose every
        # weight (and scramble the conv kernel), so take `t.data` as-is.
        return torch.from_numpy(t.data.astype(np.float32))

    return {t.name: load_tensor(t) for t in reader.tensors}


def build_encoder(W):
    """Build the fp32 PyTorch ViT + Resampler from a weight dict (eval mode)."""
    def param(t):
        return nn.Parameter(t)

    class ViTLayer(nn.Module):
        def __init__(self, idx):
            super().__init__()
            p = f"v.blk.{idx}."
            self.q  = param(W[p + "attn_q.weight"]);  self.qb = param(W[p + "attn_q.bias"])
            self.k  = param(W[p + "attn_k.weight"]);  self.kb = param(W[p + "attn_k.bias"])
            self.v  = param(W[p + "attn_v.weight"]);  self.vb = param(W[p + "attn_v.bias"])
            self.o  = param(W[p + "attn_out.weight"]); self.ob = param(W[p + "attn_out.bias"])
            self.l1w = param(W[p + "ln1.weight"]);     self.l1b = param(W[p + "ln1.bias"])
            self.l2w = param(W[p + "ln2.weight"]);     self.l2b = param(W[p + "ln2.bias"])
            # These GGUFs label the two FFN matrices the other way round; vision.cpp
            # swaps them too, so mirror that here (up: n_embd -> n_ff).
            self.fu = param(W[p + "ffn_down.weight"]); self.fub = param(W[p + "ffn_down.bias"])
            self.fd = param(W[p + "ffn_up.weight"]);   self.fdb = param(W[p + "ffn_up.bias"])
        def forward(self, x):
            B, T, _ = x.shape
            y = F.layer_norm(x, (D,), self.l1w, self.l1b, EP)
            q = F.linear(y, self.q, self.qb).view(B, T, VIT_NH, VIT_DH).transpose(1, 2)
            k = F.linear(y, self.k, self.kb).view(B, T, VIT_NH, VIT_DH).transpose(1, 2)
            v = F.linear(y, self.v, self.vb).view(B, T, VIT_NH, VIT_DH).transpose(1, 2)
            x = x + F.linear(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D), self.o, self.ob)
            y = F.layer_norm(x, (D,), self.l2w, self.l2b, EP)
            h = F.gelu(F.linear(y, self.fu, self.fub), approximate="tanh")
            return x + F.linear(h, self.fd, self.fdb)

    class VPM(nn.Module):
        def __init__(self):
            super().__init__()
            self.pc = nn.Conv2d(3, D, PS, stride=PS, bias=True)
            self.pc.weight = param(W["v.patch_embd.weight"])
            self.pc.bias   = param(W["v.patch_embd.bias"])
            self.pos_embd   = param(W["v.position_embd.weight"].contiguous())
            self.layers     = nn.ModuleList([ViTLayer(i) for i in range(NL)])
            self.plw = param(W["v.post_ln.weight"])
            self.plb = param(W["v.post_ln.bias"])
        def forward(self, img, position_ids):
            x = self.pc(img).flatten(2).transpose(1, 2)
            x = x + F.embedding(position_ids.long(), self.pos_embd)
            for layer in self.layers:
                x = layer(x)
            return F.layer_norm(x, (D,), self.plw, self.plb, EP)

    class Resampler(nn.Module):
        def __init__(self):
            super().__init__()
            self.kv   = param(W["resampler.kv.weight"])
            self.lk_w = param(W["resampler.ln_kv.weight"]);  self.lk_b = param(W["resampler.ln_kv.bias"])
            self.query = param(W["resampler.query"])
            self.lq_w = param(W["resampler.ln_q.weight"]);   self.lq_b = param(W["resampler.ln_q.bias"])
            self.qw = param(W["resampler.attn.q.weight"]);      self.qb = param(W["resampler.attn.q.bias"])
            self.kw = param(W["resampler.attn.k.weight"]);      self.kb = param(W["resampler.attn.k.bias"])
            self.vw = param(W["resampler.attn.v.weight"]);      self.vb = param(W["resampler.attn.v.bias"])
            self.ow = param(W["resampler.attn.out.weight"]);    self.ob = param(W["resampler.attn.out.bias"])
            self.lp_w = param(W["resampler.ln_post.weight"]);   self.lp_b = param(W["resampler.ln_post.bias"])
            self.pw = param(W["resampler.proj.weight"])
        def forward(self, x, pos_embed_2d):
            B = x.size(0)
            kv_base = F.layer_norm(F.linear(x, self.kv), (RD,), self.lk_w, self.lk_b, EP)
            k = kv_base + pos_embed_2d
            v = kv_base
            q = F.layer_norm(self.query[:NQ].unsqueeze(0).expand(B, -1, -1), (RD,), self.lq_w, self.lq_b, EP)
            Q = F.linear(q, self.qw, self.qb).view(B, -1, RS_NH, RS_DH).transpose(1, 2)
            K = F.linear(k, self.kw, self.kb).view(B, -1, RS_NH, RS_DH).transpose(1, 2)
            V = F.linear(v, self.vw, self.vb).view(B, -1, RS_NH, RS_DH).transpose(1, 2)
            x = F.linear(F.scaled_dot_product_attention(Q, K, V).transpose(1, 2).reshape(B, -1, RD), self.ow, self.ob)
            return F.linear(F.layer_norm(x, (RD,), self.lp_w, self.lp_b, EP), self.pw)

    class VisionEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.vpm = VPM()
            self.rs  = Resampler()
        def forward(self, pixel_values, position_ids, pos_embed_2d):
            return self.rs(self.vpm(pixel_values, position_ids), pos_embed_2d)

    return VisionEncoder().eval()


def parse_args():
    p = argparse.ArgumentParser(description="GGUF -> TensorRT engine exporter")
    p.add_argument("--gguf", default=os.environ.get("GGUF_PATH", ""),
                   help="Path to vision GGUF model")
    p.add_argument("--onnx", default=os.environ.get("ONNX_PATH", "/tmp/vit.onnx"),
                   help="Intermediate ONNX output path")
    p.add_argument("--plan", default=os.environ.get("PLAN_PATH", "/tmp/vit.plan"),
                   help="Output TRT engine path (.plan)")
    p.add_argument("--trt-lib-dir", default=os.environ.get("TRT_LIB_DIR", ""),
                   help="Path to directory containing libnvinfer.so")
    # The engine is built with a dynamic patch count; these bound the TensorRT
    # optimization profile. A 448x448 image slice is 32x32 = 1024 patches, but the
    # preprocessor rounds each side up to a patch multiple, so aspect ratios near
    # 4:1 already reach ~1088. 1152 covers everything up to 16:1; anything larger
    # falls back to the ggml graph instead of being truncated or zero-padded.
    p.add_argument("--min-patches", type=int, default=1,
                   help="Minimum patch count in the TRT profile (default: 1)")
    p.add_argument("--opt-patches", type=int, default=1024,
                   help="Patch count TensorRT optimizes for (default: 1024)")
    p.add_argument("--max-patches", type=int, default=1152,
                   help="Maximum patch count in the TRT profile (default: 1152)")
    p.add_argument("--reuse-plan", action="store_true",
                   help="Skip ONNX export + engine build when --plan already exists")
    p.add_argument("--precision", choices=("fp16", "tf32", "fp32"), default="fp16",
                   help="Engine precision: fp16 (fastest, ~0.8%% off the fp32 reference), "
                        "tf32 (FP32 engine with TF32 tensor cores, ~0.16%%), fp32 (exact to ~1e-6)")
    p.add_argument("--pin-fp32", default="norm,softmax",
                   help="Comma-separated layer categories kept in FP32 when --precision fp16: "
                        "norm,softmax,activation,elementwise,reduce,pool,all (default: norm,softmax)")
    p.add_argument("--device", default="auto",
                   help="Torch device for the reference model: auto|cuda|cpu (default: auto)")
    args = p.parse_args()
    if not args.gguf:
        p.error("--gguf is required (or set GGUF_PATH env var)")
    return args


def main():
    args = parse_args()

    if args.trt_lib_dir:
        existing = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = f"{args.trt_lib_dir}:{existing}"

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Torch device: {device}")

    # ---- Load GGUF ----
    print(f"Loading GGUF: {args.gguf}")
    W = load_weights(args.gguf)
    print(f"  {len(W)} tensors loaded")

    # ---- Model constants ----
    NP_MIN, NP_OPT, NP_MAX = args.min_patches, args.opt_patches, args.max_patches
    assert 0 < NP_MIN <= NP_OPT <= NP_MAX, "require 0 < min <= opt <= max patches"
    IMG_H = PS                         # patch height: one strip of patches
    IMG_W = PS * NP_OPT                # patch-layout input width at the opt shape

    model = build_encoder(W).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params / 1e6:.0f}M params")

    # ---- Warmup & benchmark (PyTorch) ----
    # A CPU reference of the 27-layer ViT takes seconds per forward, so trim the
    # benchmark loop there; the TRT timing loop below stays at K_TRT.
    K = 50 if device == "cuda" else 2
    inp_img = torch.randn(1, 3, IMG_H, IMG_W, device=device)
    inp_pid = torch.zeros(1, NP_OPT, dtype=torch.int32, device=device)
    inp_pe  = torch.zeros(1, NP_OPT, RD, device=device)

    with torch.no_grad():
        output = model(inp_img, inp_pid, inp_pe)
        print(f"  Input  {list(inp_img.shape)} + pos_ids + pe")
        print(f"  Output {list(output.shape)}")
        for _ in range(5):
            model(inp_img, inp_pid, inp_pe)
    if device == "cuda":
        torch.cuda.synchronize()

    pt_ms = []
    with torch.no_grad():
        for _ in range(K):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(inp_img, inp_pid, inp_pe)
            if device == "cuda":
                torch.cuda.synchronize()
            pt_ms.append((time.perf_counter() - t0) * 1000)
    print(f"PT FP32 ({device}): {np.mean(pt_ms):.1f} ms")

    TRT_LOG = trt.Logger(trt.Logger.WARNING)
    reuse = args.reuse_plan and os.path.exists(args.plan)
    if reuse:
        print(f"Reusing existing engine: {args.plan}")
        serialized = open(args.plan, "rb").read()
        plan_mb = os.path.getsize(args.plan) / 1e6
    else:
        # ---- Export ONNX ----
        print("Exporting ONNX...")
        torch.onnx.export(model, (inp_img, inp_pid, inp_pe), args.onnx,
                          input_names=["pixel_values", "position_ids", "pos_embed_2d"],
                          output_names=["f"], opset_version=18,
                          dynamic_axes={
                              "pixel_values": {3: "strip_w"},   # = patch_size * n_pos
                              "position_ids": {1: "n_pos"},
                              "pos_embed_2d": {1: "n_pos"},
                          })
        onnx.save(onnx.load(args.onnx), args.onnx, save_as_external_data=False)
        print(f"  {os.path.getsize(args.onnx) / 1e6:.1f} MB")

        # ---- Build TRT engine ----
        builder = trt.Builder(TRT_LOG)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, TRT_LOG)
        with open(args.onnx, "rb") as f:
            parser.parse(f.read())

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
        if args.precision == "fp16":
            config.set_flag(trt.BuilderFlag.FP16)
            # FP16 covers every tensor in the graph, so the residual stream and the
            # softmax inputs get rounded on each of the 27 layers. Layers whose
            # output feeds straight into a reduction (norms, softmax) or that only
            # scale/offset are cheap in FP32 and dominate the error, so pin them.
            pin_types = {
                "norm":        (trt.LayerType.NORMALIZATION,),
                "softmax":     (trt.LayerType.SOFTMAX,),
                "activation":  (trt.LayerType.ACTIVATION,),
                "elementwise": (trt.LayerType.ELEMENTWISE,),
                "reduce":      (trt.LayerType.REDUCE,),
                "pool":        (trt.LayerType.POOLING,),
            }
            wanted = {c.strip().lower() for c in args.pin_fp32.split(",") if c.strip()}
            if "all" in wanted:
                wanted = set(pin_types)
            unknown = wanted - set(pin_types) - {"none", ""}
            if unknown:
                p.error(f"unknown --pin-fp32 categories: {','.join(sorted(unknown))}")
            pin = tuple(t for c in wanted for t in pin_types.get(c, ()))
            kept = 0
            for i in range(network.num_layers):
                layer = network.get_layer(i)
                if layer.type in pin:
                    layer.precision = trt.DataType.FLOAT
                    kept += 1
            print(f"  {kept} layers pinned to FP32 ({','.join(sorted(wanted)) or 'none'})")
        elif args.precision == "fp32":
            # TensorRT enables TF32 by default and TF32 also carries just 10 mantissa
            # bits, so `--precision fp32` would otherwise behave much like `tf32`.
            config.clear_flag(trt.BuilderFlag.TF32)
            print("  TF32 disabled (true FP32 math)")
        else:
            config.set_flag(trt.BuilderFlag.TF32)
            print("  TF32 enabled (FP32 tensors, 10-bit mantissa tensor cores)")


        profile = builder.create_optimization_profile()
        profile.set_shape("pixel_values",
                          (1, 3, PS, PS * NP_MIN), (1, 3, PS, PS * NP_OPT), (1, 3, PS, PS * NP_MAX))
        profile.set_shape("position_ids",
                          (1, NP_MIN), (1, NP_OPT), (1, NP_MAX))
        profile.set_shape("pos_embed_2d",
                          (1, NP_MIN, RD), (1, NP_OPT, RD), (1, NP_MAX, RD))
        config.add_optimization_profile(profile)

        print("Building TRT engine...")
        serialized = builder.build_serialized_network(network, config)
        assert serialized, "TRT build failed"
        with open(args.plan, "wb") as f:
            f.write(serialized)
        plan_mb = os.path.getsize(args.plan) / 1e6
        print(f"  {plan_mb:.1f} MB")

    # ---- Verify PT vs TRT over several patch counts (dynamic shape) ----
    # Buffers are managed through cuda-python so this works even with a CPU-only
    # torch build (the Torch reference model is just math, device does not matter).
    from cuda.bindings import driver as cud

    print("Verifying (dynamic patch count)...")
    cud.cuInit(0)
    # Use the primary context: TensorRT creates its own streams/events on it, so a
    # private context would make engine teardown fail after we destroy it.
    _, cu_dev = cud.cuDeviceGet(0)
    _, cu_ctx = cud.cuDevicePrimaryCtxRetain(cu_dev)
    cud.cuCtxSetCurrent(cu_ctx)
    runtime = trt.Runtime(TRT_LOG)
    engine = runtime.deserialize_cuda_engine(serialized)
    exec_ctx = engine.create_execution_context()
    _, cu_stream = cud.cuStreamCreate(0)

    def make_buffers(n_pos):
        strip_w = PS * n_pos
        # Non-zero positions / pos-embed on purpose: tracing with zeros lets an
        # export bug in the position path pass verification unseen.
        host = {
            "pixel_values":  np.random.randn(1, 3, IMG_H, strip_w).astype(np.float32),
            "position_ids":  np.random.randint(0, 4900, size=(1, n_pos), dtype=np.int32),
            "pos_embed_2d":  np.random.randn(1, n_pos, RD).astype(np.float32),
            "f":             np.empty(NQ * RD, dtype=np.float32),
        }
        for name in ("pixel_values", "position_ids", "pos_embed_2d"):
            assert exec_ctx.set_input_shape(name, host[name].shape), \
                f"set_input_shape({name}, {host[name].shape}) failed"

        bufs = {}
        for name, arr in host.items():
            _, dev = cud.cuMemAlloc(arr.nbytes)
            bufs[name] = [arr, dev]
            exec_ctx.set_tensor_address(name, dev)
            if name != "f":
                cud.cuMemcpyHtoD(dev, arr.ctypes.data, arr.nbytes)
        return bufs

    def exec_buffers(bufs):
        exec_ctx.execute_async_v3(cu_stream)
        cud.cuStreamSynchronize(cu_stream)

    def read_output(bufs):
        arr, dev = bufs["f"]
        cud.cuMemcpyDtoH(arr.ctypes.data, dev, arr.nbytes)
        return arr.copy()

    def free_buffers(bufs):
        for _, dev in bufs.values():
            cud.cuMemFree(dev)

    def torch_ref(bufs):
        img = torch.from_numpy(bufs["pixel_values"][0]).to(device)
        pid = torch.from_numpy(bufs["position_ids"][0]).to(device)
        pe  = torch.from_numpy(bufs["pos_embed_2d"][0]).to(device)
        with torch.no_grad():
            return model(img, pid, pe).flatten().cpu().numpy()

    for n_pos in sorted({NP_MIN, max(NP_MIN, 576), NP_OPT, NP_MAX}):
        bufs = make_buffers(n_pos)
        exec_buffers(bufs)
        b = read_output(bufs)
        a = torch_ref(bufs)
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        print(f"  n_pos={n_pos:5d}: PT vs TRT cos={cos:.10f}, max|diff|={np.abs(a - b).max():.5f}")
        free_buffers(bufs)

    # ---- TRT benchmark (opt shape) ----
    opt_bufs = make_buffers(NP_OPT)
    for _ in range(5):
        exec_buffers(opt_bufs)

    K_TRT = 50
    trt_ms = []
    for _ in range(K_TRT):
        t0 = time.perf_counter()
        exec_buffers(opt_bufs)
        trt_ms.append((time.perf_counter() - t0) * 1000)
    free_buffers(opt_bufs)

    cud.cuStreamDestroy(cu_stream)
    # Release TRT objects while the context is still current, then let the
    # primary context be reclaimed by the runtime at process exit.
    del exec_ctx
    del engine
    del runtime
    cud.cuDevicePrimaryCtxRelease(cu_dev)

    print(f"\n  ViT+Resampler  {n_params / 1e6:.1f}M params")
    print(f"  Engine         {plan_mb:.1f} MB  {args.precision.upper()}, patches [{NP_MIN}, {NP_MAX}] (opt {NP_OPT})")
    print(f"  PT  FP32 ({device})  {np.mean(pt_ms):.1f} ms")
    print(f"  TRT {args.precision.upper():4s}      {np.mean(trt_ms):.1f} ms")
    if device == "cuda":
        print(f"  Speedup        {np.mean(pt_ms) / np.mean(trt_ms):.1f}x")
    else:
        print("  (torch reference is CPU-only here; use the engine benchmark for latency)")


if __name__ == "__main__":
    main()
