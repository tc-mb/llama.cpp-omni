#!/usr/bin/env python3
"""Stage the MiniCPM-o-5_5 LLM weights and a llama.cpp-compatible config.

The merged checkpoint stores the text tower under `llm.` with the HF MiniCPM-o
naming (`llm.model.layers.*`, `llm.lm_head.*`). convert_hf_to_gguf.py expects a
Qwen3.5-MoE style directory: plain `model.layers.*` weights plus a config whose
top-level fields are the text config, plus a tokenizer it can load without
remote code.

Usage:
    python stage_o5_llm.py --ckpt <merged.pt> --hf-dir <hf dir> --output-dir <dir>
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file


# Fields the Qwen3_5 text converter reads from config.json.
TEXT_KEYS = (
    "hidden_size", "intermediate_size", "num_attention_heads", "num_hidden_layers",
    "num_key_value_heads", "head_dim", "max_position_embeddings", "rms_norm_eps",
    "hidden_act", "vocab_size", "tie_word_embeddings", "attention_bias",
    "attention_dropout", "partial_rotary_factor", "rope_parameters",
    "layer_types", "mamba_ssm_dtype", "linear_conv_kernel_dim",
    "linear_key_head_dim", "linear_num_key_heads", "linear_value_head_dim",
    "linear_num_value_heads", "num_experts", "num_experts_per_tok",
    "moe_intermediate_size", "shared_expert_intermediate_size",
    "mlp_only_layers", "mtp_use_dedicated_embeddings",
    "attn_output_gate", "output_router_logits", "router_aux_loss_coef",
    "bos_token_id", "eos_token_id", "pad_token_id",
)



def build_text_config(hf_config: dict, with_mtp: bool = False) -> dict:
    config = {"architectures": ["Qwen3_5MoeForCausalLM"], "model_type": "qwen3_5_moe_text"}
    for key in TEXT_KEYS:
        if key in hf_config:
            config[key] = hf_config[key]
    if with_mtp:
        config["mtp_num_hidden_layers"] = hf_config.get("mtp_num_hidden_layers", 1)
    missing = [k for k in ("hidden_size", "num_hidden_layers", "num_attention_heads", "vocab_size")
               if k not in config]
    if missing:
        raise SystemExit(f"config.json is missing text fields: {missing}")
    return config


# Copied verbatim; tokenizer_config.json is rewritten by stage_tokenizer().
TOKENIZER_FILES = ("tokenizer.json", "special_tokens_map.json", "chat_template.jinja")

# The HF dir ships a remote-code tokenizer class. MiniCPMOTokenizerFast only adds
# id accessors on top of Qwen2TokenizerFast (vocab and pre-tokenizer unchanged),
# so the staged dir names the base class and drops the custom-code hooks.
CUSTOM_TO_BASE_TOKENIZER = {"MiniCPMOTokenizerFast": "Qwen2TokenizerFast"}
CUSTOM_TOKENIZER_KEYS = ("auto_map", "bad_token_ids")


def stage_tokenizer(hf_dir: Path, out_dir: Path) -> None:
    for name in ("tokenizer.json", "tokenizer_config.json"):
        if not (hf_dir / name).is_file():
            raise FileNotFoundError(f"{hf_dir / name} is required to stage the tokenizer")
    for name in TOKENIZER_FILES:
        if (hf_dir / name).is_file():
            shutil.copyfile(hf_dir / name, out_dir / name)
    config = json.loads((hf_dir / "tokenizer_config.json").read_text())
    for key in CUSTOM_TOKENIZER_KEYS:
        config.pop(key, None)
    cls = config.get("tokenizer_class")
    config["tokenizer_class"] = CUSTOM_TO_BASE_TOKENIZER.get(cls, cls)
    (out_dir / "tokenizer_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--hf-dir", type=Path, required=True,
                        help="MiniCPM-o HF dir with config.json and tokenizer files")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--with-mtp", action="store_true",
                        help="Keep mtp.* tensors (nextn / speculative decoding)")
    args = parser.parse_args()

    hf_config = json.loads((args.hf_dir / "config.json").read_text())
    config = build_text_config(hf_config, with_mtp=args.with_mtp)
    print(f"text config: model_type={config['model_type']} hidden={config['hidden_size']} "
          f"layers={config['num_hidden_layers']} experts={config.get('num_experts')} "
          f"vocab={config['vocab_size']}")

    state = torch.load(args.ckpt, map_location="cpu", mmap=True, weights_only=True)
    print(f"loaded {len(state)} tensors")

    out_state = {}
    skipped = []
    for name, tensor in state.items():
        if not name.startswith("llm."):
            continue
        short = name[len("llm."):]
        if short.startswith("mtp.") and not args.with_mtp:
            skipped.append(short)
            continue
        out_state[short] = tensor

    print(f"kept {len(out_state)} tensors, skipped {len(skipped)} (mtp)")
    if skipped:
        print(f"  skipped sample: {skipped[:5]}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("converting to bfloat16 and writing safetensors (this is the big one)")
    save_file({name: tensor.to(torch.bfloat16).contiguous() for name, tensor in out_state.items()},
              args.output_dir / "model.safetensors")
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    stage_tokenizer(args.hf_dir, args.output_dir)
    size = (args.output_dir / "model.safetensors").stat().st_size / 1e9
    print(f"wrote {args.output_dir / 'model.safetensors'} ({size:.1f} GB)")


if __name__ == "__main__":
    main()
