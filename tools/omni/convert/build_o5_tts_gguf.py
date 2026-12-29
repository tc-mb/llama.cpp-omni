"""Build the MiniCPM-o-5_5 TTS GGUF in the llama-arch layout the runtime loads.

The O45 deployment pipeline produced the TTS GGUF through surgery +
convert_hf_to_gguf.py. The O5 checkpoint ships as a split tts .pt
(split_o5_ckpt.py output), so this script assembles the same llama-arch GGUF
directly:

- standard llama tensors (blk.*, token_embd, output_norm) with the q/k RoPE
  permute convert_hf_to_gguf.py applies (LlamaModel.permute),
- the extra tensors the runtime reads (emb_text, emb_code, head_code merged
  from its weight-norm parametrization, projector_semantic/projector_spk).

The file format is the same as the O45 TTS GGUF: only standard llama.* /
tokenizer.* keys, no custom metadata. Extra tensors keep the torch-natural
layout (gguf dims [hidden, num_audio] for head_code), exactly what
convert_hf_to_gguf.py writes.

Usage:
    python build_o5_tts_gguf.py \
        --tts <split/tts/minicpmo.tts> --config <staged-tts/config.json> \
        --output <o5-tts-F16.gguf>
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "gguf-py"))
import gguf

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--tts", type=Path, required=True, help="tts/minicpmo.tts from split_o5_ckpt.py")
parser.add_argument("--config", type=Path, required=True, help="staged TTS config.json (the tts_config sub-object)")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

SRC = args.tts
OUT = args.output
CFG = json.loads(args.config.read_text())

state = torch.load(SRC, map_location="cpu", weights_only=True)
print("loaded", len(state), "tensors")

g = state["head_code.0.parametrizations.weight.original0"].float()  # (6562,1)
v = state["head_code.0.parametrizations.weight.original1"].float()  # (6562,768)
head_code = (g * v / v.norm(dim=1, keepdim=True)).numpy()
state["head_code.0.weight"] = torch.from_numpy(head_code)

NL = CFG["num_hidden_layers"]
w = gguf.GGUFWriter(OUT, "llama")
w.add_uint32("llama.block_count", NL)
w.add_uint32("llama.context_length", CFG.get("max_position_embeddings", 4096))
w.add_uint32("llama.embedding_length", CFG["hidden_size"])
w.add_uint32("llama.feed_forward_length", CFG["intermediate_size"])
w.add_uint32("llama.attention.head_count", CFG["num_attention_heads"])
w.add_uint32("llama.attention.head_count_kv", CFG["num_key_value_heads"])
w.add_float32("llama.rope.freq_base", CFG.get("rope_theta", 10000.0))
w.add_float32("llama.attention.layer_norm_rms_epsilon", CFG.get("rms_norm_eps", 1e-6))
hd = CFG["hidden_size"] // CFG["num_attention_heads"]
w.add_uint32("llama.attention.key_length", hd)
w.add_uint32("llama.attention.value_length", hd)
w.add_uint32("llama.rope.dimension_count", hd)
w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
VOCAB = state["model.embed_tokens.weight"].shape[0]
w.add_uint32("llama.vocab_size", VOCAB)

w.add_token_list(["t%d" % i for i in range(VOCAB)])
w.add_bool("tokenizer.ggml.add_space_prefix", False)
w.add_string("tokenizer.ggml.model", "gpt2")
w.add_string("tokenizer.ggml.pre", "kimi-k2")
w.add_uint32("tokenizer.ggml.bos_token_id", 0)
w.add_uint32("tokenizer.ggml.eos_token_id", 0)
w.add_uint32("tokenizer.ggml.unknown_token_id", 0)
w.add_uint32("tokenizer.ggml.padding_token_id", 0)
w.add_bool("tokenizer.ggml.add_bos_token", False)

def put(name, tensor, f16=True):
    arr = tensor.float().numpy()
    arr = np.ascontiguousarray(arr.astype(np.float16 if f16 and arr.ndim == 2 else np.float32))
    w.add_tensor(name, arr)

put("token_embd.weight", state["model.embed_tokens.weight"])
for i in range(NL):
    p = f"model.layers.{i}."
    q = f"blk.{i}."
    put(q + "attn_norm.weight", state[p + "input_layernorm.weight"], f16=False)
    put(q + "ffn_norm.weight", state[p + "post_attention_layernorm.weight"], f16=False)
    # Convert q/k weights to llama.cpp's interleaved RoPE layout.
    def permute_qk(w, n_head):
        return (w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:])
                 .swapaxes(1, 2).reshape(w.shape))
    put(q + "attn_q.weight", permute_qk(state[p + "self_attn.q_proj.weight"], CFG["num_attention_heads"]))
    put(q + "attn_k.weight", permute_qk(state[p + "self_attn.k_proj.weight"], CFG["num_key_value_heads"]))
    put(q + "attn_v.weight", state[p + "self_attn.v_proj.weight"])
    put(q + "attn_output.weight", state[p + "self_attn.o_proj.weight"])
    put(q + "ffn_gate.weight", state[p + "mlp.gate_proj.weight"])
    put(q + "ffn_up.weight", state[p + "mlp.up_proj.weight"])
    put(q + "ffn_down.weight", state[p + "mlp.down_proj.weight"])
put("output_norm.weight", state["model.norm.weight"], f16=False)
put("emb_code.0.weight", state["emb_code.0.weight"])
put("emb_text.weight", state["emb_text.weight"])
put("head_code.0.weight", state["head_code.0.weight"])
for proj in ("projector_semantic", "projector_spk"):
    for lin in ("linear1", "linear2"):
        for kind in ("weight", "bias"):
            put(f"{proj}.{lin}.{kind}", state[f"{proj}.{lin}.{kind}"], f16=(kind == "weight"))
    for kind in ("weight", "bias"):
        put(f"{proj}_norm.{kind}", state[f"{proj}_norm.{kind}"], f16=False)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
print("wrote", OUT)
