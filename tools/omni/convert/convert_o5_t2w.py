#!/usr/bin/env python3
"""Convert O5 T2W weights and optionally prepare a reference prompt cache."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "gguf-py"))
import gguf
from convert_causal_hift import convert as convert_causal


def packed_cache(cache, steps=10):
    """Map the reference's batch/step/layer axes to the existing C++ layouts."""
    result = {}
    for name, value in cache.items():
        if name == "conformer_cnn_cache":
            result[name] = value.transpose(1, 2)
        elif name == "conformer_att_cache":
            if value.shape[1] != 1:
                raise ValueError("Only batch-one prompts are supported")
            result[name] = value.squeeze(1)
        elif name == "estimator_cnn_cache":
            value = value[:steps]
            s, d, b, c, t = value.shape
            result[name] = value.permute(2, 0, 1, 4, 3).reshape(b, s * d, t, c)
        elif name == "estimator_att_cache":
            value = value[:steps]
            s, d, b, h, t, c = value.shape
            result[name] = value.permute(2, 0, 1, 3, 4, 5).reshape(b, s * d * h, t, c)
        else:
            raise ValueError(f"Unknown flow cache: {name}")
    return {name: value.float().contiguous().cpu().numpy() for name, value in result.items()}


def finish(writer):
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def write_prompt(path, cache, spk, steps=10):
    writer = gguf.GGUFWriter(path, "t2w_prompt_cache")
    writer.add_tensor("prompt_cache.spk_cb", spk.float().contiguous().cpu().numpy())
    for name, value in packed_cache(cache, steps).items():
        writer.add_tensor("prompt_cache." + name, value)
    finish(writer)


def convert(args):
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.assets / "flow.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    groups = {"encoder": ("encoder.", "upsample_encoder_v2"),
              "flow_matching": ("decoder.", "flow_matching"),
              "flow_extra": ("", "flow_extra")}
    for filename, (prefix, architecture) in groups.items():
        writer = gguf.GGUFWriter(args.output / (filename + ".gguf"), architecture)
        for name, value in state.items():
            if prefix:
                if not name.startswith(prefix):
                    continue
                name = name[len(prefix):]
            elif name.startswith(("encoder.", "decoder.")):
                continue
            if value.ndim == 3 and value.shape[-1] == 1:
                value = value.squeeze(-1)
            writer.add_tensor(name, np.ascontiguousarray(value.float().numpy()))
        finish(writer)
    convert_causal(args.assets / "hift.pt", args.assets / "config.yaml", args.output / "causal_hift.gguf")
    if args.prompt_wav:
        if not args.reference:
            raise ValueError("--reference is required to freeze the Python prompt preprocessing")
        source = args.reference / "extras/minicpmo-utils/src"
        sys.path.insert(0, str(source))
        from stepaudio2.token2wav import Token2wav
        model = Token2wav(args.assets, float16=False, n_timesteps=args.steps)
        cache, _ = model.set_stream_cache(args.prompt_wav)
        _, _, spk, _, _ = model.cache[str(args.prompt_wav)]
        write_prompt(args.output / "prompt_cache.gguf", cache, spk, steps=args.steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--prompt-wav", type=Path)
    parser.add_argument("--steps", type=int, choices=(5, 10), default=10,
                        help="DiT prompt cache steps: 5 for the Mac/device five-step cache, 10 for the reference")
    convert(parser.parse_args())
