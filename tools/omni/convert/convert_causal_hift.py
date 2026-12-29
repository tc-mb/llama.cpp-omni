#!/usr/bin/env python3
"""Convert the delivered O5 causal HiFT checkpoint for the native GGML F32 path."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "gguf-py"))
import gguf


def config_values(path):
    root = yaml.compose(Path(path).read_text())
    sections = {key.value: value for key, value in root.value}
    hift = {key.value: value for key, value in sections["hift"].value}
    values = {}
    for name in ("in_channels", "base_channels", "nb_harmonics", "conv_pre_look_right"):
        values[name] = int(hift[name].value)
    for name in ("nsf_alpha", "nsf_sigma", "nsf_voiced_threshold", "lrelu_slope", "audio_limit"):
        values[name] = float(hift[name].value)
    for name in ("upsample_rates", "upsample_kernel_sizes", "resblock_kernel_sizes", "source_resblock_kernel_sizes"):
        values[name] = [int(item.value) for item in hift[name].value]
    values["sample_rate"] = int(sections["sample_rate"].value)
    values["istft"] = {key.value: int(value.value) for key, value in hift["istft_params"].value}
    expected = {"in_channels": 80, "base_channels": 512, "nb_harmonics": 8,
                "sample_rate": 24000, "conv_pre_look_right": 4,
                "upsample_rates": [8, 5, 3], "upsample_kernel_sizes": [16, 11, 7],
                "resblock_kernel_sizes": [3, 7, 11], "source_resblock_kernel_sizes": [7, 7, 11],
                "istft": {"n_fft": 16, "hop_len": 4}}
    for name, value in expected.items():
        if values[name] != value:
            raise ValueError(f"Unsupported O5 configuration: {name}={values[name]!r}")
    for name in ("resblock_dilation_sizes", "source_resblock_dilation_sizes"):
        if [[int(item.value) for item in row.value] for row in hift[name].value] != [[1, 3, 5]] * 3:
            raise ValueError(f"Unsupported {name}")
    return values


def effective_weights(state):
    result = {}
    for name, tensor in state.items():
        if name.endswith(".parametrizations.weight.original1") or name.endswith(".weight_v"):
            continue
        dtype = torch.float32
        if name.endswith(".parametrizations.weight.original0"):
            prefix = name.removesuffix(".parametrizations.weight.original0")
            g = tensor.to(dtype)
            v = state[prefix + ".parametrizations.weight.original1"].to(dtype)
            tensor = torch._weight_norm(v, g, 0)
            name = prefix + ".weight"
        elif name.endswith(".weight_g"):
            prefix = name.removesuffix(".weight_g")
            tensor = torch._weight_norm(state[prefix + ".weight_v"].to(dtype), tensor.to(dtype), 0)
            name = prefix + ".weight"
        result[name] = tensor.to(dtype).contiguous().numpy()
    return result


def convert(checkpoint, config, output):
    values = config_values(config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    writer = gguf.GGUFWriter(output, "causal_hift")
    for name in ("nsf_alpha", "nsf_sigma", "nsf_voiced_threshold", "lrelu_slope", "audio_limit"):
        writer.add_float32("causal_hift." + name, values[name])
    for name, tensor in effective_weights(state).items():
        writer.add_tensor(name, np.ascontiguousarray(tensor))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.checkpoint, args.config, args.output)
