#!/usr/bin/env python3
"""Convert the O5 token2mel (DiT) estimator to a CoreML mlpackage for the ANE.

Why this exists
---------------
On a phone the flow-matching DiT is the part of token2wav that does not fit.
`flow_matching.gguf` is 437 MiB and each 1 s window runs a 16-layer transformer
at hidden 512. Measured on an iPhone 18 Pro Max:

  * CPU: the vocoder thread stops consuming after the first speak unit
    (42 pushes, 5 consumed, queue grows to 35) — it never finishes one window.
  * GPU: its weights push the Metal wired limit over and the process is killed
    by jetsam at a footprint of only 3.6 GiB.

The ANE has neither problem, so the DiT goes there while the LLM keeps the GPU
and the vocoder keeps a few CPU cores. `ane_o45_tts/` holds such a package for
O45, but the architecture differs (it cannot be reused as-is).

The O45 package and the existing C++ bridge
(`tools/omni/coreml/coreml_t2w_dit.mm`) define the schema, and this script
matches it **exactly** so one code path serves both:

    in:  x[2,80,56]  mu[2,80,56]  t[2]  spks[2,80]  cond[2,80,56]
         cnn_cache_in[32,1024,2]  att_cache_in[32,8,600,128]  attn_mask[2,56,656]
    out: feat[2,80,56]  cnn_cache_out[32,1024,2]  att_cache_out[32,8,600,128]

The B=2 axis is the classifier-free-guidance pair the reference already
evaluates in one pass (cond + zeroed cond).

Architecture, read from flow_matching.gguf (394 tensors)
-------------------------------------------------------
  16 blocks, hidden 512, 8 heads (d_head 64), n_mels 80
  in_proj 320 -> 512; 320 = the x/mu/spks/cond concat (4 x 80)
  per block: attn(q,k,v,proj + affine q/k norms)
             conv(3x3 -> parameterless LayerNorm -> mish -> 3x3)
             mlp (512-2048-512, **GELU**)
             9-way adaLN modulation
  block norm1/2/3 and the output norm are **parameterless**
  cnn cache = [conv1 input history (80) ; conv2 input history (512)] = 1024
  att cache = [K ; V] per head = 2 * d_head = 128
"""

import argparse
import math
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

# Schema constants, shared with coreml_t2w_dit.h
CHUNK = 56
MAX_CACHE = 600
BATCH = 2


def print_geometry():
    print(f"export geometry: tokens={CHUNK} cache={MAX_CACHE} batch={BATCH}")


def set_geometry(tokens, cache):
    """Override export geometry (CoreML shapes are fixed at compile time)."""
    global CHUNK, MAX_CACHE
    CHUNK = int(tokens)
    MAX_CACHE = int(cache)


# ---------------------------------------------------------------- GGUF reader

def _read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def read_gguf_tensors(path):
    """Return {name: fp32 ndarray}; ggml ne[0] is fastest, so shapes reverse."""
    f = open(path, "rb")
    assert f.read(4) == b"GGUF", "not a GGUF file"
    struct.unpack("<I", f.read(4))[0]
    n_tensors, n_kv = struct.unpack("<QQ", f.read(16))

    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
              10: "Q", 11: "q", 12: "d"}

    def read_val(t):
        if t == 8:
            return _read_str(f)
        if t == 9:
            et = struct.unpack("<I", f.read(4))[0]
            n = struct.unpack("<Q", f.read(8))[0]
            return [read_val(et) for _ in range(n)]
        fmt = scalar[t]
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

    kv = {}
    for _ in range(n_kv):
        k = _read_str(f)
        t = struct.unpack("<I", f.read(4))[0]
        kv[k] = read_val(t)

    infos = []
    for _ in range(n_tensors):
        name = _read_str(f)
        nd = struct.unpack("<I", f.read(4))[0]
        ne = [struct.unpack("<q", f.read(8))[0] for _ in range(nd)]
        ttype = struct.unpack("<I", f.read(4))[0]
        off = struct.unpack("<Q", f.read(8))[0]
        infos.append((name, ne, ttype, off))

    align = kv.get("general.alignment", 32)
    data_start = f.tell()
    data_start = (data_start + (align - 1)) // align * align

    out = {}
    for name, ne, ttype, off in infos:
        n_elem = int(np.prod(ne)) if ne else 1
        f.seek(data_start + off)
        if ttype == GGML_TYPE_F32:
            arr = np.frombuffer(f.read(4 * n_elem), dtype=np.float32).copy()
        elif ttype == GGML_TYPE_F16:
            arr = np.frombuffer(f.read(2 * n_elem), dtype=np.float16).astype(np.float32)
        else:
            raise ValueError(f"{name}: unsupported ggml type {ttype}")
        out[name] = arr.reshape(tuple(reversed(ne)))
    f.close()
    return out, kv


# ---------------------------------------------------------------- torch model

def ln(x):
    """Parameterless LayerNorm — the O5 DiT has no norm affine weights."""
    return torch.nn.functional.layer_norm(x, (512,), None, None, 1e-6)


class DiTBlock(nn.Module):
    def __init__(self, p, hidden, n_heads):
        super().__init__()
        self.hidden, self.n_heads = hidden, n_heads
        self.d_head = hidden // n_heads
        for k, v in p.items():
            setattr(self, k, v)

    def forward(self, x, c, att_cache, cnn_cache, mask, row_select):
        # adaLN: SiLU(c) -> linear -> 9 chunks of [C]
        ada = torch.nn.functional.linear(torch.nn.functional.silu(c), self.ada_w, self.ada_b)
        ada = ada.reshape(BATCH, 9, self.hidden)
        sh_a, sc_a, g_a = ada[:, 0], ada[:, 1], ada[:, 2]
        sh_m, sc_m, g_m = ada[:, 3], ada[:, 4], ada[:, 5]
        sh_c, sc_c, g_c = ada[:, 6], ada[:, 7], ada[:, 8]

        # --- attention residual ---
        xn = ln(x) * (1 + sc_a[:, None]) + sh_a[:, None]
        H, D, T = self.n_heads, self.d_head, CHUNK
        q = torch.nn.functional.linear(xn, self.to_q_w, self.to_q_b).reshape(BATCH, T, H, D).transpose(1, 2)
        k = torch.nn.functional.linear(xn, self.to_k_w, self.to_k_b).reshape(BATCH, T, H, D).transpose(1, 2)
        v = torch.nn.functional.linear(xn, self.to_v_w, self.to_v_b).reshape(BATCH, T, H, D).transpose(1, 2)
        q = torch.nn.functional.layer_norm(q, (D,), self.qn_w, self.qn_b, 1e-6)
        k = torch.nn.functional.layer_norm(k, (D,), self.kn_w, self.kn_b, 1e-6)
        #
        #   keys = ggml_concat(new_keys, k_cache_slice, dim=time)
        mask4 = mask.reshape(BATCH, 1, CHUNK, CHUNK + MAX_CACHE)
        k_cache, v_cache = att_cache[..., :D], att_cache[..., D:]
        k_all = torch.cat([k, k_cache], dim=2)
        v_all = torch.cat([v, v_cache], dim=2)
        new_cache = torch.cat([k_all[:, :, :MAX_CACHE], v_all[:, :, :MAX_CACHE]], dim=-1)
        scores = torch.matmul(q, k_all.transpose(-1, -2)) / math.sqrt(D)
        probs = torch.softmax(scores + mask4, dim=-1)
        a = torch.matmul(probs, v_all).transpose(1, 2).reshape(BATCH, T, self.hidden)
        x = x + torch.nn.functional.linear(a, self.proj_w, self.proj_b) * g_a[:, None]

        # --- conv residual: conv3x3 -> LN -> mish -> conv3x3 ---
        # C++ packs the cache as concat(cache1, cache2) where cache1 is conv1's
        # input history (C channels) and cache2 is conv2's input history (C), so
        # the 1024-wide cache is [C ; C] = [512 ; 512].
        #
        # Reference: CausalConv1d.forward_chunk caches the last 2 frames of the
        # conv INPUT (concat([cache, x]) then take [..., -2:] BEFORE the conv),
        # not the output.  Earlier exports took the last two frames of the conv
        # output, which diverged from ggml once the cache was non-zero.
        #
        # Runtime T varies (T = 2 * tokens, up to CHUNK), so the valid frames are
        # left-aligned and the history is picked with a one-hot selector passed
        # as an input ([B, CHUNK, 2], column 0 selects frame T-2, column 1 T-1).
        # Zero-padded rows after T never enter these products.
        xn = ln(x) * (1 + sc_c[:, None]) + sh_c[:, None]
        h_in = xn.transpose(1, 2)                   # [B, 512, CHUNK]
        new_c1 = torch.bmm(h_in, row_select)        # [B, 512, 2]
        c1, c2 = cnn_cache[:, :self.hidden], cnn_cache[:, self.hidden:]
        h = torch.nn.functional.conv1d(torch.cat([c1, h_in], dim=2), self.c1_w, self.c1_b)
        h = torch.nn.functional.layer_norm(h.transpose(1, 2), (self.hidden,), self.c3_w, self.c3_b, 1e-5)
        h = h * torch.tanh(torch.nn.functional.softplus(h))   # [B, CHUNK, 512]
        new_c2 = torch.bmm(h.transpose(1, 2), row_select)    # [B, 512, 2]
        h = torch.nn.functional.conv1d(torch.cat([c2, h.transpose(1, 2)], dim=2), self.c6_w, self.c6_b)
        x = x + h.transpose(1, 2) * g_c[:, None]
        cn = torch.cat([new_c1, new_c2], dim=1)   # [B, 1024, 2]

        # --- mlp residual (GELU, not SiLU) ---
        xn = ln(x) * (1 + sc_m[:, None]) + sh_m[:, None]
        h = torch.nn.functional.gelu(torch.nn.functional.linear(xn, self.f1_w, self.f1_b))
        h = torch.nn.functional.linear(h, self.f2_w, self.f2_b)
        return x + h * g_m[:, None], new_cache, cn


def cnn_cache_split(cnn_cache, hidden):
    """cnn_cache is [B, 1024, 2]: the first `hidden` channels are conv1's input
    history, the rest are conv2's."""
    return cnn_cache[:, :hidden], cnn_cache[:, hidden:]


class DiT(nn.Module):
    def __init__(self, t, n_layers, hidden, n_heads):
        super().__init__()
        self.hidden, self.n_heads = hidden, n_heads
        self.n_layers = n_layers
        self.rows = n_layers * BATCH
        g = lambda n: torch.from_numpy(t[n]).float()
        self.in_w, self.in_b = g("estimator.in_proj.weight"), g("estimator.in_proj.bias")
        self.t_w0, self.t_b0 = g("estimator.t_embedder.mlp.0.weight"), g("estimator.t_embedder.mlp.0.bias")
        self.t_w2, self.t_b2 = g("estimator.t_embedder.mlp.2.weight"), g("estimator.t_embedder.mlp.2.bias")
        self.fin_ada_w = g("estimator.final_layer.adaLN_modulation.1.weight")
        self.fin_ada_b = g("estimator.final_layer.adaLN_modulation.1.bias")
        self.fin_w = g("estimator.final_layer.linear.weight")
        self.fin_b = g("estimator.final_layer.linear.bias")

        self.blocks = nn.ModuleList()
        for i in range(n_layers):
            p = f"estimator.blocks.{i}."
            self.blocks.append(DiTBlock({
                "to_q_w": g(p + "attn.to_q.weight"), "to_q_b": g(p + "attn.to_q.bias"),
                "to_k_w": g(p + "attn.to_k.weight"), "to_k_b": g(p + "attn.to_k.bias"),
                "to_v_w": g(p + "attn.to_v.weight"), "to_v_b": g(p + "attn.to_v.bias"),
                "proj_w": g(p + "attn.proj.weight"), "proj_b": g(p + "attn.proj.bias"),
                "qn_w": g(p + "attn.q_norm.weight"), "qn_b": g(p + "attn.q_norm.bias"),
                "kn_w": g(p + "attn.k_norm.weight"), "kn_b": g(p + "attn.k_norm.bias"),
                "ada_w": g(p + "adaLN_modulation.1.weight"), "ada_b": g(p + "adaLN_modulation.1.bias"),
                "c1_w": g(p + "conv.block.1.weight"), "c1_b": g(p + "conv.block.1.bias"),
                "c3_w": g(p + "conv.block.3.weight"), "c3_b": g(p + "conv.block.3.bias"),
                "c6_w": g(p + "conv.block.6.weight"), "c6_b": g(p + "conv.block.6.bias"),
                "f1_w": g(p + "mlp.fc1.weight"), "f1_b": g(p + "mlp.fc1.bias"),
                "f2_w": g(p + "mlp.fc2.weight"), "f2_b": g(p + "mlp.fc2.bias"),
            }, hidden, n_heads))

    def forward(self, x, mu, t, spks, cond, attn_mask, row_select, *caches):
        #
        n = self.n_layers
        atts_in = caches[:n]
        cnns_in = caches[n:]

        half = 128
        freqs = [math.exp(-math.log(10000.0) * i / half) for i in range(half)]
        fr = torch.tensor(freqs, dtype=torch.float32)
        args = t.reshape(-1)[:, None] * fr[None, :] * 1000.0
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        c = torch.nn.functional.linear(torch.nn.functional.silu(
            torch.nn.functional.linear(emb, self.t_w0, self.t_b0)), self.t_w2, self.t_b2)

        h = torch.cat([x, mu, spks.expand(-1, CHUNK, -1), cond], dim=-1)
        h = torch.nn.functional.linear(h, self.in_w, self.in_b)

        outs = []
        for i, blk in enumerate(self.blocks):
            h, na, nc = blk(h, c, atts_in[i], cnns_in[i], attn_mask[i * BATCH:(i + 1) * BATCH], row_select)
            outs.append(na)
            outs.append(nc)

        ada = torch.nn.functional.linear(torch.nn.functional.silu(c), self.fin_ada_w, self.fin_ada_b)
        ada = ada.reshape(BATCH, 2, self.hidden)
        h = ln(h) * (1 + ada[:, 1:2]) + ada[:, 0:1]
        feat = torch.nn.functional.linear(h, self.fin_w, self.fin_b)
        return (feat, *outs)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="O5 flow_matching.gguf")
    ap.add_argument("--out", required=True, help="output directory for the CoreML package")
    ap.add_argument("--name", default="")
    ap.add_argument("--tokens", type=int, default=50, help="DiT input rows (runtime T upper bound)")
    ap.add_argument("--cache", type=int, default=0, help="att cache frames = prompt_frames + 100; 0 = infer from dump")
    ap.add_argument("--check", action="store_true", help="only run the torch forward")
    args = ap.parse_args()

    set_geometry(args.tokens, args.cache or MAX_CACHE)
    if not args.name:
        args.name = f"ane_o5_t2w_dit_f16_chunk{CHUNK}_cache{MAX_CACHE}"
    print_geometry()

    t, _ = read_gguf_tensors(args.gguf)
    n_layers = 1 + max(int(n.split(".")[2]) for n in t if n.startswith("estimator.blocks."))
    hidden = t["estimator.blocks.0.attn.to_q.weight"].shape[0]
    n_heads = hidden // t["estimator.blocks.0.attn.q_norm.weight"].shape[0]
    print(f"DiT: layers={n_layers} hidden={hidden} heads={n_heads}")

    model = DiT(t, n_layers, hidden, n_heads).eval()
    D = hidden // n_heads
    x = torch.randn(BATCH, CHUNK, 80)
    mu = torch.randn(BATCH, CHUNK, 80)
    tt = torch.rand(BATCH)
    spks = torch.randn(BATCH, 1, 80)
    cond = torch.zeros(BATCH, CHUNK, 80)
    mask = torch.zeros(n_layers * BATCH, CHUNK, CHUNK + MAX_CACHE)
    row_select = torch.zeros(BATCH, CHUNK, 2)
    row_select[:, CHUNK - 2, 0] = 1.0
    row_select[:, CHUNK - 1, 1] = 1.0
    atts = [torch.zeros(BATCH, n_heads, MAX_CACHE, 2 * D) for _ in range(n_layers)]
    cnns = [torch.zeros(BATCH, 1024, 2) for _ in range(n_layers)]
    inputs = (x, mu, tt, spks, cond, mask, row_select, *atts, *cnns)

    with torch.no_grad():
        out = model(*inputs)
    print(f"forward ok: {len(out)} outputs; feat {tuple(out[0].shape)} "
          f"att {tuple(out[1].shape)} cnn {tuple(out[2].shape)}")
    if args.check:
        return

    import coremltools as ct

    out_path = Path(args.out) / f"{args.name}.mlpackage"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    traced = torch.jit.trace(model, inputs)

    ct_inputs = [
        ct.TensorType(name="x", shape=(BATCH, CHUNK, 80)),
        ct.TensorType(name="mu", shape=(BATCH, CHUNK, 80)),
        ct.TensorType(name="t", shape=(BATCH,)),
        ct.TensorType(name="spks", shape=(BATCH, 1, 80)),
        ct.TensorType(name="cond", shape=(BATCH, CHUNK, 80)),
        ct.TensorType(name="attn_mask", shape=(n_layers * BATCH, CHUNK, CHUNK + MAX_CACHE)),
        ct.TensorType(name="row_select", shape=(BATCH, CHUNK, 2)),
    ]
    ct_inputs += [ct.TensorType(name=f"att_cache_in_{i}", shape=(BATCH, n_heads, MAX_CACHE, 2 * D))
                  for i in range(n_layers)]
    ct_inputs += [ct.TensorType(name=f"cnn_cache_in_{i}", shape=(BATCH, 1024, 2))
                  for i in range(n_layers)]

    ct_outputs = [ct.TensorType(name="feat")]
    for i in range(n_layers):
        ct_outputs.append(ct.TensorType(name=f"att_cache_out_{i}"))
        ct_outputs.append(ct.TensorType(name=f"cnn_cache_out_{i}"))

    ml = ct.convert(
        traced,
        inputs=ct_inputs,
        outputs=ct_outputs,
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        convert_to="mlprogram",
    )
    try:
        ud = ml._spec.description.metadata.userDefined
        for k, v in {
            "depth": str(n_layers),
            "batch": str(BATCH),
            "chunk_size": str(CHUNK),
            "max_cache_len": str(MAX_CACHE),
            "num_heads": str(n_heads),
            "head_dim": str(D),
            "out_channels": "80",
        }.items():
            ud[k] = v
    except Exception as exc:
        print("warn: failed to write geometry metadata:", exc)
    ml.save(str(out_path))
    print("saved", out_path)


if __name__ == "__main__":
    main()
