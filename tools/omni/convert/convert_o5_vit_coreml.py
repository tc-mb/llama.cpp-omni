#!/usr/bin/env python3
"""Export the MiniCPM-o-5_5 vision tower (SigLIP ViT + merger) to CoreML for the ANE.

Usage:
    python convert_o5_vit_coreml.py --gguf <vision.gguf> --out <dir> [--name <model>]
"""

import argparse
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_BF16 = 30

GEOM = {}   # filled from the gguf metadata

SNAP = {}
SNAP_DIR = None


def snap(name, t):
    if SNAP_DIR is not None:
        SNAP[name] = t.detach().float().numpy()

# ---------------------------------------------------------------- GGUF reader


def read_gguf(path):
    """Return ({name: fp32 array}, metadata). ggml ne[0] is fastest, so reverse."""
    f = open(path, "rb")
    assert f.read(4) == b"GGUF", "not a GGUF file"
    struct.unpack("<I", f.read(4))[0]
    n_tensors, n_kv = struct.unpack("<QQ", f.read(16))

    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
              10: "Q", 11: "q", 12: "d"}

    def read_str():
        (n,) = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8", "replace")

    def read_val(t):
        if t == 8:
            return read_str()
        if t == 9:
            (et,) = struct.unpack("<I", f.read(4))
            (n,) = struct.unpack("<Q", f.read(8))
            return [read_val(et) for _ in range(n)]
        fmt = "<" + scalar[t]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

    meta = {}
    for _ in range(n_kv):
        k = read_str()
        (t,) = struct.unpack("<I", f.read(4))
        meta[k] = read_val(t)

    infos = []
    for _ in range(n_tensors):
        name = read_str()
        (nd,) = struct.unpack("<I", f.read(4))
        ne = [struct.unpack("<q", f.read(8))[0] for _ in range(nd)]
        (ttype,) = struct.unpack("<I", f.read(4))
        (off,) = struct.unpack("<Q", f.read(8))
        infos.append((name, ne, ttype, off))

    align = meta.get("general.alignment", 32)
    data_start = f.tell()
    data_start = (data_start + align - 1) // align * align

    out = {}
    for name, ne, ttype, off in infos:
        n_elem = int(np.prod(ne)) if ne else 1
        f.seek(data_start + off)
        if ttype == GGML_TYPE_F32:
            arr = np.frombuffer(f.read(4 * n_elem), dtype=np.float32).copy()
        elif ttype == GGML_TYPE_F16:
            arr = np.frombuffer(f.read(2 * n_elem), dtype=np.float16).astype(np.float32)
        elif ttype == GGML_TYPE_BF16:
            raw = np.frombuffer(f.read(2 * n_elem), dtype=np.uint16)
            arr = (raw.astype(np.uint32) << 16).view(np.float32).copy()
        else:
            raise ValueError(f"{name}: unsupported ggml type {ttype}")
        out[name] = arr.reshape(tuple(reversed(ne)))
    f.close()
    return out, meta


# ---------------------------------------------------------------- torch model


def window_cells(x, grid):
    """Split [1, grid, grid, C] into the four 2x2 offsets, each [1, grid/2, grid/2, C].

    Offset order is (0,0), (0,1), (1,0), (1,1) — the order the C++ builds
    vit_merger_ds_idx_{0..3} and vit_merger_window_idx with.
    """
    h = x[:, 0::2]           # rows 2i      [1, grid/2, grid, C]
    l = x[:, 1::2]           # rows 2i+1
    return (h[:, :, 0::2], h[:, :, 1::2], l[:, :, 0::2], l[:, :, 1::2])


def cells_to_grid(p0, p1, p2, p3):
    """Inverse of window_cells: four [1, g, g, C] -> [1, 2g, 2g, C].

    Built from stack+reshape rather than a 6-D permute so the exporter has no rank
    that ANE scheduling dislikes.
    """
    b, h, w, c = p0.shape
    even = torch.stack([p0, p1], dim=3).reshape(b, h, 2 * w, c)
    odd = torch.stack([p2, p3], dim=3).reshape(b, h, 2 * w, c)
    return torch.stack([even, odd], dim=2).reshape(b, 2 * h, 2 * w, c)


class MHA(nn.Module):
    """Self-attention over the token axis, batch 1, shapes fixed at export time."""

    def __init__(self, p, prefix, heads, dim):
        super().__init__()
        self.heads = heads
        self.dim = dim
        g = lambda s: torch.from_numpy(p[f"{prefix}.{s}"]).float()
        self.wq, self.bq = g("attn_q.weight"), g("attn_q.bias")
        self.wk, self.bk = g("attn_k.weight"), g("attn_k.bias")
        self.wv, self.bv = g("attn_v.weight"), g("attn_v.bias")
        self.wo, self.bo = g("attn_out.weight"), g("attn_out.bias")

    def forward(self, x, t):
        # x [1, t, C]; `t` is passed in as a Python int — deriving it from
        # x.shape inside trace would hand coremltools a symbolic reshape shape.
        h, d = self.heads, self.dim // self.heads
        q = F.linear(x, self.wq, self.bq).reshape(1, t, h, d).transpose(1, 2)
        k = F.linear(x, self.wk, self.bk).reshape(1, t, h, d).transpose(1, 2)
        v = F.linear(x, self.wv, self.bv).reshape(1, t, h, d).transpose(1, 2)
        # kq_scale is 1/sqrt(d_head) in vision.cpp; ggml_soft_max_ext applies it
        # after the matmul, then adds the (here absent) mask.
        s = torch.matmul(q, k.transpose(-1, -2)) / (d ** 0.5)
        a = torch.matmul(torch.softmax(s, dim=-1), v)
        a = a.transpose(1, 2).reshape(1, t, self.dim)
        return F.linear(a, self.wo, self.bo)


class ViTBlock(nn.Module):
    def __init__(self, p, i, blk, heads, ff):
        super().__init__()
        self.attn = MHA(p, f"v.blk.{i}", heads, blk)
        g = lambda s: torch.from_numpy(p[f"v.blk.{i}.{s}"]).float()
        self.ln1_w, self.ln1_b = g("ln1.weight"), g("ln1.bias")
        self.ln2_w, self.ln2_b = g("ln2.weight"), g("ln2.bias")
        # Pick the up projection by input width: the gguf stores them swapped.
        up_w, up_b = ("ffn_up.weight", "ffn_up.bias")
        if p[f"v.blk.{i}.{up_w}"].shape[1] != blk:
            up_w, up_b, down_w, down_b = "ffn_down.weight", "ffn_down.bias", "ffn_up.weight", "ffn_up.bias"
        else:
            down_w, down_b = "ffn_down.weight", "ffn_down.bias"
        self.up_w, self.up_b = g(up_w), g(up_b)
        self.dn_w, self.dn_b = g(down_w), g(down_b)
        assert self.up_w.shape[1] == blk and self.dn_w.shape[1] == ff

    def forward(self, x, t, tag=None):
        c = self.attn.dim
        h = F.layer_norm(x, (c,), self.ln1_w, self.ln1_b, GEOM["eps"])
        x = x + self.attn(h, t)
        h = F.layer_norm(x, (c,), self.ln2_w, self.ln2_b, GEOM["eps"])
        h = F.linear(h, self.up_w, self.up_b)
        h = F.gelu(h, approximate="tanh")          # FFN_GELU
        x = x + F.linear(h, self.dn_w, self.dn_b)
        if tag is not None:
            snap(f"layer_out_{tag}", x)
        return x


class ViT(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.grid = GEOM["grid"]
        self.insert = GEOM["insert"]
        self.n_layers = GEOM["layers"]
        self.dim = GEOM["dim"]
        g = lambda s: torch.from_numpy(p[s]).float()

        # patch embedding is a 14x14/stride-14 conv, i.e. a matmul on each patch
        w = g("v.patch_embd.weight")                  # [C, 3, kh, kw]
        self.pe_w = w.reshape(w.shape[0], -1)
        self.pe_b = g("v.patch_embd.bias")

        self.layers = nn.ModuleList(
            [ViTBlock(p, i, self.dim, GEOM["heads"], GEOM["ffn"]) for i in range(self.n_layers)])

        # layer-6 window-attention merger
        self.m_ln_w, self.m_ln_b = g("v.vit_merger.ln1.weight"), g("v.vit_merger.ln1.bias")
        self.m_attn = MHA(p, "v.vit_merger", GEOM["heads"], self.dim)
        self.m_ds_ln_w, self.m_ds_ln_b = g("v.vit_merger.ds_ln.weight"), g("v.vit_merger.ds_ln.bias")
        self.m_up_w, self.m_up_b = g("v.vit_merger.ds_ffn_up.weight"), g("v.vit_merger.ds_ffn_up.bias")
        self.m_dn_w, self.m_dn_b = g("v.vit_merger.ds_ffn_down.weight"), g("v.vit_merger.ds_ffn_down.bias")

        self.post_ln_w, self.post_ln_b = g("v.post_ln.weight"), g("v.post_ln.bias")
        self.mm_ln_w, self.mm_ln_b = g("mm.input_norm.weight"), g("mm.input_norm.bias")
        self.mm_up_w, self.mm_up_b = g("mm.up.weight"), g("mm.up.bias")
        self.mm_dn_w, self.mm_dn_b = g("mm.down.weight"), g("mm.down.bias")

    def window_attn(self, x):
        """Attention inside each 2x2 window, exactly the block-diagonal masked
        attention the C++ runs after reordering tokens window-major."""
        g = self.grid
        cells = window_cells(x.reshape(1, g, g, self.dim), g)
        flat = [c.reshape(1, -1, self.dim) for c in cells]
        w = torch.stack(flat, dim=2)                  # [1, n_ds, 4, C]
        n, k = w.shape[1], w.shape[2]
        h, d = self.m_attn.heads, self.dim // self.m_attn.heads
        q = F.linear(w, self.m_attn.wq, self.m_attn.bq).reshape(1, n, k, h, d).permute(0, 3, 1, 2, 4)
        kk = F.linear(w, self.m_attn.wk, self.m_attn.bk).reshape(1, n, k, h, d).permute(0, 3, 1, 2, 4)
        vv = F.linear(w, self.m_attn.wv, self.m_attn.bv).reshape(1, n, k, h, d).permute(0, 3, 1, 2, 4)
        s = torch.matmul(q, kk.transpose(-1, -2)) / (d ** 0.5)
        a = torch.matmul(torch.softmax(s, dim=-1), vv)
        a = a.permute(0, 2, 3, 1, 4).reshape(1, n, k, self.dim)
        out = F.linear(a, self.m_attn.wo, self.m_attn.bo)

        p0, p1, p2, p3 = (out[:, :, j].reshape(1, g // 2, g // 2, self.dim) for j in range(4))
        return cells_to_grid(p0, p1, p2, p3).reshape(1, g * g, self.dim)

    def downsample_mlp(self, x, g, ln_w, ln_b, w_up, b_up, w_dn, b_dn, act, with_mean):
        # `g` is the token grid edge (32 in-tower, 16 for the final projection),
        # passed in rather than derived from x.shape for the same reason as `t`.
        cells = [c.reshape(1, -1, self.dim) for c in window_cells(x.reshape(1, g, g, self.dim), g)]
        cat = torch.cat(cells, dim=-1)                # [1, T/4, 4C]
        n = F.layer_norm(cat, (4 * self.dim,), ln_w, ln_b, GEOM["eps"])
        if with_mean:
            snap("vit_merger_ds_normed", n)
        n = act(F.linear(n, w_up, b_up))
        n = F.linear(n, w_dn, b_dn)
        if not with_mean:
            return n
        # Only the in-tower merger keeps the mean of the four tokens; the final
        # projection (build_minicpm_o_5's second merger) goes straight to the MLP.
        mean = (cells[0] + cells[1] + cells[2] + cells[3]) * 0.25
        return mean + n

    def forward(self, pixels, pos):
        c = self.dim
        patch = GEOM["patch"]
        n_patch = self.grid * self.grid

        # strip [1, 3, patch, n_patch*patch] -> one row per patch, channel-major
        x = pixels.reshape(1, 3, patch, n_patch, patch).permute(0, 3, 1, 2, 4)
        x = x.reshape(1, n_patch, 3 * patch * patch)
        x = F.linear(x, self.pe_w, self.pe_b) + pos.to(pixels.dtype)
        snap("pos_embed", x)

        for i in range(self.insert + 1):
            x = self.layers[i](x, n_patch, i)

        # merger: window attention, then 2x2 downsample MLP
        h = F.layer_norm(x, (c,), self.m_ln_w, self.m_ln_b, GEOM["eps"])
        snap("vit_merger_attn_inp_normed", h)
        wa = self.window_attn(h)
        snap("vit_merger_attn_out", wa)
        x = x + wa
        snap("vit_merger_attn_residual", x)
        x = self.downsample_mlp(x, self.grid, self.m_ds_ln_w, self.m_ds_ln_b,
                                self.m_up_w, self.m_up_b, self.m_dn_w, self.m_dn_b,
                                lambda t: F.gelu(t, approximate="tanh"), with_mean=True)
        snap("vit_merger_ds_out", x)

        for i in range(self.insert + 1, self.n_layers):
            x = self.layers[i](x, n_patch // 4, i)

        x = F.layer_norm(x, (c,), self.post_ln_w, self.post_ln_b, GEOM["eps"])
        snap("post_ln", x)
        # final merger projects into the LLM space; nn.GELU() here, i.e. erf
        x = self.downsample_mlp(x, self.grid // 2, self.mm_ln_w, self.mm_ln_b,
                                self.mm_up_w, self.mm_up_b, self.mm_dn_w, self.mm_dn_b,
                                lambda t: F.gelu(t), with_mean=False)
        snap("merger_out", x)
        return x


# ---------------------------------------------------------------- helpers


def set_geometry(meta):
    GEOM["patch"] = int(meta["clip.vision.patch_size"])
    GEOM["dim"] = int(meta["clip.vision.embedding_length"])
    GEOM["layers"] = int(meta["clip.vision.block_count"])
    GEOM["heads"] = int(meta["clip.vision.attention.head_count"])
    GEOM["ffn"] = int(meta["clip.vision.feed_forward_length"])
    GEOM["eps"] = float(meta["clip.vision.attention.layer_norm_epsilon"])
    GEOM["insert"] = int(meta["clip.vision.wa_layer_indexes"][0])
    GEOM["grid"] = int(meta["clip.vision.image_size"]) // GEOM["patch"]


def synth_strip(nx, ny, patch):
    """The deterministic test image `tools/mtmd/clip_coreml/coreml_test.cpp` builds.

    Regenerated here so `--dump-reference` can hand that test a reference for the
    same pixels: the point is to check the C++ strip packing and the CoreML call,
    not to re-check torch.
    """
    ys, xs = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    img = np.empty((ny, nx, 3), dtype=np.float32)
    for c in range(3):
        img[:, :, c] = np.sin(0.017 * (xs * 3 + c * 7)).astype(np.float32) * \
                       np.cos(0.013 * (ys * 5 + c)).astype(np.float32)
    pw, ph = nx // patch, ny // patch
    strip = np.zeros((3, patch, pw * ph * patch), dtype=np.float32)
    for py in range(ph):
        for px in range(pw):
            p = py * pw + px
            blk = img[py * patch:(py + 1) * patch, px * patch:(px + 1) * patch, :]
            for pi in range(patch):
                for c in range(3):
                    strip[c, pi, p * patch:(p + 1) * patch] = blk[pi, :, c]
    return strip.reshape(1, 3, patch, pw * ph * patch)


def pos_rows(table, grid, side):
    """Gather learned position rows for a 32x32 grid from the 70x70 bucket table.

    Mirrors coreml_position_rows(): rows follow the source grid, which is the
    patch grid of the tile itself (side == grid for a square 448 tile).
    """
    nps = int(round(table.shape[0] ** 0.5))
    dim = table.shape[1]
    out = np.zeros((side * side, 1, dim), dtype=np.float32)
    for y in range(side):
        for x in range(side):
            bh = int(np.floor(nps * y / grid))
            bw = int(np.floor(nps * x / grid))
            out[y * side + x, 0] = table[bh * nps + bw]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="MiniCPM-o-5-vision-F16.gguf")
    ap.add_argument("--out", required=True, help="output directory for the CoreML package")
    ap.add_argument("--name", default="ane_o5_vit_f16")
    ap.add_argument("--check", action="store_true", help="only run the torch forward")
    ap.add_argument("--ref-strip", help="use this dumped strip instead of random pixels")
    ap.add_argument("--ref-pos", help="matching dumped position rows")
    ap.add_argument("--snap-dir", help="write per-stage tensors for comparison with Omni_DEBUG_GRAPH_DIR")
    ap.add_argument("--dump-reference", action="store_true",
                    help="write <name>_ref.bin / <name>_pos.bin for tools/mtmd/clip_coreml/coreml_test")
    args = ap.parse_args()
    global SNAP_DIR
    SNAP_DIR = args.snap_dir

    t, meta = read_gguf(args.gguf)
    set_geometry(meta)
    g = GEOM
    print(f"tower: grid={g['grid']} dim={g['dim']} layers={g['layers']} heads={g['heads']} "
          f"ffn={g['ffn']} insert={g['insert']} eps={g['eps']:g}")

    model = ViT(t).eval()
    n_patch = g["grid"] * g["grid"]
    tokens = n_patch // 16
    embed = int(model.mm_dn_w.shape[0])
    print(f"io: {n_patch} patches -> {tokens} tokens, {embed} dim")

    patch = g["patch"]
    if args.dump_reference and not args.ref_strip:
        # Default to the image coreml_test.cpp regenerates, so the reference is
        # comparable without shipping pixels around.
        strip = synth_strip(g["grid"] * patch, g["grid"] * patch, patch)
        print("using the coreml_test synthetic 448x448 image")
    elif args.ref_strip:
        strip = np.fromfile(args.ref_strip, dtype=np.float32)
        assert strip.size == 3 * patch * n_patch * patch, strip.size
        strip = strip.reshape(1, 3, patch, n_patch * patch)
    else:
        strip = np.random.default_rng(0).standard_normal((1, 3, patch, n_patch * patch)).astype(np.float32)
    if args.ref_pos:
        pos = np.fromfile(args.ref_pos, dtype=np.float32).reshape(1, n_patch, g["dim"])
    else:
        pos = pos_rows(t["v.position_embd.weight"], g["grid"], g["grid"]).reshape(1, n_patch, g["dim"])

    inp = (torch.from_numpy(strip).float(), torch.from_numpy(pos).float())
    with torch.no_grad():
        out = model(*inp)
    print(f"forward ok: {tuple(out.shape)} mean={out.mean():.4f} std={out.std():.4f} "
          f"absmax={out.abs().max():.3f}")
    if args.dump_reference:
        d = Path(args.out)
        d.mkdir(parents=True, exist_ok=True)
        np.ascontiguousarray(out.numpy(), dtype=np.float32).tofile(d / f"{args.name}_ref.bin")
        np.ascontiguousarray(pos.reshape(-1), dtype=np.float32).tofile(d / f"{args.name}_pos.bin")
        print("dumped reference to", d / f"{args.name}_ref.bin")
        return 0

    if SNAP_DIR:
        Path(SNAP_DIR).mkdir(parents=True, exist_ok=True)
        for k, v in SNAP.items():
            np.ascontiguousarray(v.reshape(-1, v.shape[-1])).tofile(Path(SNAP_DIR) / f"{k}.bin")
        print(f"snapped {len(SNAP)} stages to {SNAP_DIR}")

    if args.check:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        np.save(Path(args.out) / f"{args.name}_torch.npy", out.numpy())
        return

    import coremltools as ct

    out_path = Path(args.out) / f"{args.name}.mlpackage"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    traced = torch.jit.trace(model, inp, strict=False)

    # Half precision in and out: the ANE wants fp16 and the C++ bridge builds the
    # input array from the model description, so the declared dtype is the contract.
    # `pos` stays fp32 — clip_coreml.mm always hands it over as Float32.
    ml = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="pixels", shape=tuple(strip.shape), dtype=np.float16),
            ct.TensorType(name="pos", shape=tuple(pos.shape), dtype=np.float32),
        ],
        outputs=[ct.TensorType(name="output", dtype=np.float16)],
        minimum_deployment_target=ct.target.macOS14,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        convert_to="mlprogram",
    )
    ml.save(str(out_path))
    print("saved", out_path)

    compiled_dir = out_path.parent / "compiled"
    compiled_dir.mkdir(exist_ok=True)
    rc = subprocess.run(["xcrun", "coremlcompiler", "compile", str(out_path), str(compiled_dir)]).returncode
    if rc != 0:
        print("coremlcompiler failed", file=sys.stderr)
        return 1
    print("compiled", compiled_dir / f"{args.name}.mlmodelc")

    # The converted model should reproduce the traced graph closely; a larger gap
    # means something in the graph was folded or dropped and the A/B against ggml
    # will be off.
    ref = out.numpy()
    cmp_inputs = {"pixels": strip.astype(np.float16), "pos": pos.astype(np.float32)}
    spec_out = ml.predict(cmp_inputs)["output"]
    d = np.abs(spec_out.astype(np.float32) - ref)
    cos = float((spec_out.astype(np.float32).ravel() * ref.ravel()).sum() /
                (np.linalg.norm(spec_out.astype(np.float32)) * np.linalg.norm(ref) + 1e-12))
    print(f"mlpackage vs torch: max|d|={d.max():.4f} mean|d|={d.mean():.5f} cos={cos:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
