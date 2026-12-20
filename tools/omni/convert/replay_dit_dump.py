#!/usr/bin/env python3
"""Replay one dumped DiT step in torch and compare against the C++ ggml output.

The purpose is narrow and important: decide, empirically, what the ggml attention
actually does with the cache, instead of inferring it from the code. The
ambiguities that matter are

  1. the time order of `cat(new, old)` vs `cat(old, new)`, and
  2. whether the tail-600 truncation drops the *new* frames.

Getting either wrong would silently produce wrong audio, so this script tries
each variant and reports which one reproduces the dumped `dphi`.

Usage:
    python replay_dit_dump.py /tmp/t2wdump/chunk0 [--tokens 22] [--cache 842]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_o5_dit_coreml as mod


def read_meta(d):
    meta = {}
    for line in (d / "meta.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            meta[parts[0]] = [int(x) for x in parts[1:]] if parts[1] != "-" else None
    return meta


def load(d, name, shape):
    a = np.fromfile(d / f"{name}.bin", dtype=np.float32)
    t = torch.from_numpy(a.reshape(tuple(reversed(shape))))
    while t.dim() > 3 and t.shape[0] == 1:
        t = t.squeeze(0)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--tokens", type=int, default=0, help="0 = infer from meta")
    ap.add_argument("--cache", type=int, default=0)
    ap.add_argument("--gguf", required=True, help="O5 flow_matching.gguf")
    args = ap.parse_args()

    d = Path(args.dir)
    meta = read_meta(d)
    T = args.tokens or meta["x_in"][1]
    tc = args.cache or meta["att0"][1]
    print(f"tokens={T} t_cache={tc} dphi={meta['dphi']}")

    mod.set_geometry(T, tc)

    t_all, _ = mod.read_gguf_tensors(args.gguf)
    n_layers = 1 + max(int(n.split(".")[2]) for n in t_all if n.startswith("estimator.blocks."))
    hidden = t_all["estimator.blocks.0.attn.to_q.weight"].shape[0]
    n_heads = hidden // t_all["estimator.blocks.0.attn.q_norm.weight"].shape[0]
    model = mod.DiT(t_all, n_layers, hidden, n_heads).eval()

    C = meta["x_in"][0]
    B = meta["x_in"][2]          # B_total = 2
    x = load(d, "x_in", meta["x_in"])        # [C,T,B]
    cat = load(d, "cond_cat", meta["cond_cat"])
    tv = load(d, "t_in", meta["t_in"])
    ref = load(d, "dphi", meta["dphi"])      # [C,T,B]

    x_btc = x.contiguous()
    mu_btc = cat[:, :, 0:C].contiguous()
    spks_btc = cat[:, :, C:2 * C].contiguous()
    cond_btc = cat[:, :, 2 * C:3 * C].contiguous()

    atts, cnns = [], []
    for i in range(n_layers):
        atts.append(load(d, f"att{i}", meta["att0"]).contiguous())
        cnns.append(load(d, f"cnn{i}", meta["cnn0"]).permute(0, 2, 1).contiguous())

    mask = torch.zeros(n_layers * B, T, T + tc)

    def run(desc):
        with torch.no_grad():
            out = model(x_btc, mu_btc, tv, spks_btc, cond_btc, mask, *atts, *cnns)
        feat = out[0]
        got = feat.permute(2, 1, 0).contiguous()
        a = ref.permute(2, 1, 0).reshape(-1).numpy()
        b = got.reshape(-1).numpy()
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        rel = float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-12))
        print(f"  {desc:<44} cos={cos:.6f} rel_l2={rel:.4f}")
        return cos

    print("variant                                   metric")
    run("current model ([new,old] + tail cache)")

    with torch.no_grad():
        zero_att = [torch.zeros_like(a) for a in atts]
        feat = model(x_btc, mu_btc, tv, spks_btc, cond_btc, mask, *zero_att, *cnns)[0]
    got = feat.permute(2, 1, 0).contiguous()
    a = ref.permute(2, 1, 0).reshape(-1).numpy()
    b = got.reshape(-1).numpy()
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    print(f"  {'zero cache (new only)':<44} cos={cos:.6f}")


if __name__ == "__main__":
    main()
