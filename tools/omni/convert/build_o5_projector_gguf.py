"""Build the MiniCPM-o-5_5 TTS projector GGUF (projector_semantic only).

omni.cpp loads a small standalone projector file next to the TTS model
(tts_bin_dir). For O45 it ships with the model; for O5 it is assembled from the
split checkpoint. Weight dims are inferred by the loader from the tensors
themselves (linear1.bias length = output dim), so any LLM hidden size works.

Usage:
    python build_o5_projector_gguf.py \
        --tts <split/tts/minicpmo.tts> --output <o5-projector.gguf>
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "gguf-py"))
import gguf

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--tts", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

state = torch.load(args.tts, map_location="cpu", weights_only=True)
w = gguf.GGUFWriter(str(args.output), "minicpmo-projector")
for name in ("linear1.weight", "linear2.weight"):
    arr = state["projector_semantic." + name].float().numpy()  # torch (out, in)
    w.add_tensor(name, np.ascontiguousarray(arr.astype(np.float16)))
for name in ("linear1.bias", "linear2.bias"):
    arr = state["projector_semantic." + name].float().numpy()
    w.add_tensor(name, np.ascontiguousarray(arr.astype(np.float32)))
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
print("linear1:", tuple(state["projector_semantic.linear1.weight"].shape))
print("wrote", args.output)
