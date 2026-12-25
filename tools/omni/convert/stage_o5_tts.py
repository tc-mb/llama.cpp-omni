#!/usr/bin/env python3
"""Stage the split MiniCPM-o-5_5 TTS weights into the layout convert_tts.py expects.

convert_tts.py reads `<dir>/model.safetensors` plus `<dir>/config.json`, where the
config is the TTS sub-config (not the whole MiniCPM-o config).

Usage:
    python stage_o5_tts.py --tts <minicpmo.tts> --hf-config <config.json> --output-dir <dir>
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tts", type=Path, required=True, help="tts/minicpmo.tts from split_o5_ckpt.py")
    parser.add_argument("--hf-config", type=Path, required=True, help="MiniCPM-o config.json holding tts_config")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    state = torch.load(args.tts, map_location="cpu", weights_only=True)
    print(f"loaded {len(state)} tts tensors from {args.tts}")

    config = json.loads(args.hf_config.read_text())["tts_config"]
    print(f"tts_config: hidden={config['hidden_size']} layers={config['num_hidden_layers']} "
          f"heads={config['num_attention_heads']} patch={config['intermediate_size']} "
          f"llm_hidden={config.get('llm_hidden_size')}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_file({name: tensor.contiguous() for name, tensor in state.items()},
              args.output_dir / "model.safetensors")
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"wrote {args.output_dir / 'model.safetensors'} and config.json")


if __name__ == "__main__":
    main()
