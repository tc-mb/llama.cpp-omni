## MiniCPM-V 4.7

### Prepare models and code

Download [MiniCPM-V-4.7](https://huggingface.co/openbmb/MiniCPM-V-4.7) PyTorch model from huggingface to "MiniCPM-V-4.7" folder.

The model must be the standard `transformers` checkpoint (no `trust_remote_code` for the text and vision graph used here); the architecture in `config.json` is `MiniCPMV4_7ForConditionalGeneration` with a `qwen3_5_text` (or `qwen3_5_moe_text`) text model and a SigLIP-based vision tower plus a window-attention `vit_merger`, same as MiniCPM-V 4.6.

If the checkpoint ships no MTP weights, pass `--no-mtp` to skip the nextn layers.

### Build llama.cpp

If there are differences in usage, please refer to the official build [documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)

Clone llama.cpp:
```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
```

Build llama.cpp using `CMake`:
```bash
cmake -B build
cmake --build build --config Release
```


### Usage of MiniCPM-V 4.7

MiniCPM-V 4.7 is converted directly through `scripts/convert_hf_to_gguf.py`. The same script is invoked twice on the original Hugging Face directory: once to produce the language-model GGUF and once with `--mmproj` to produce the multimodal projector GGUF.

```bash
# language model
python ./scripts/convert_hf_to_gguf.py ../MiniCPM-V-4.7 --outfile ../MiniCPM-V-4.7/ggml-model-f16.gguf --no-mtp

# multimodal projector (vision tower + window-attention vit_merger + DownsampleMLP merger)
python ./scripts/convert_hf_to_gguf.py ../MiniCPM-V-4.7 --mmproj --outfile ../MiniCPM-V-4.7/mmproj-model-f16.gguf

# optional: quantize to Q4_K_M
./build/bin/llama-quantize ../MiniCPM-V-4.7/ggml-model-f16.gguf ../MiniCPM-V-4.7/ggml-model-Q4_K_M.gguf Q4_K_M
```

The default projector merges 16x (4x4 patches into one token). To keep 4x more visual tokens, copy the model dir and set `"downsample_mode": "4x"` in the copy's `preprocessor_config.json` before running the `--mmproj` conversion; the loader reads `clip.vision.projector.scale_factor` to pick the graph.


Inference on Linux or Mac
```bash
# run in single-turn mode
./build/bin/llama-mtmd-cli -m ../MiniCPM-V-4.7/ggml-model-f16.gguf --mmproj ../MiniCPM-V-4.7/mmproj-model-f16.gguf -c 4096 --jinja --image xx.jpg -p "What is in the image?"

# run in conversation mode
./build/bin/llama-mtmd-cli -m ../MiniCPM-V-4.7/ggml-model-Q4_K_M.gguf --mmproj ../MiniCPM-V-4.7/mmproj-model-f16.gguf --jinja
```

The chat template enables thinking by default. Pass `--chat-template-kwargs '{"enable_thinking": false}'` to `llama-server` to turn it off.

### Decoding with libmtmd

`llama-mtmd-cli` uses `mtmd_tokenize_for_decode()` followed by `mtmd_helper_eval_chunks()`.
This keeps the overview, detail crops, delimiters and row breaks on one canvas per image.
Keep the text model alive during encoding: the delimiters use its token embeddings.
Use `mtmd_tokenize()` instead if you need raw projected tiles with separate text delimiters.

Count tokens for KV capacity, but use the returned `new_n_past` for the next decode.
For example, a 448×448 overview with the 16× projector occupies 66 rows including
the delimiters, but advances the position by only 9. With the 4× projector the same
image occupies 258 rows and advances by 17. If the prompt ends in an image, pass
`logits_last = true` to obtain logits from its closing delimiter.

### Single-device Ascend example

Build with the [optional K-quant kernels](../backend/CANN.md#optional-k-quant-kernels).
For an Ascend 310P3, use `-DSOC_TYPE=Ascend310P3` and replace `build-a3` with
`build-310p` below. The 16× `mmproj-model-f16.gguf` includes BF16 projection
weights. On 310P, check `reserve_compute_meta: graph splits = 1` as well as
`CLIP using CANN0 backend`: selecting the device alone does not rule out CPU fallback.

For the 35B-A3B Q4_K_M model, select the same logical device for the decoder and vision encoder:

```sh
cmake --build build-a3 --target llama-mtmd-cli test-mtmd-canvas
MTMD_BACKEND_DEVICE=CANN0 GGML_CANN_WEIGHT_NZ=off GGML_CANN_OPERATOR_FUSION=off \
    build-a3/bin/llama-mtmd-cli -m "$MODEL" --mmproj "$MMPROJ" \
    -dev CANN0 -ngl 99 -ot '^token_embd[.]weight$=CANN0' --no-repack -fit off -fa off \
    -c 4096 -b 128 -ub 32 -t 4 --jinja --temp 0 --image "$IMAGE" -p 'What is in the image?' -lv 4
```

Check for `CLIP using CANN0 backend` in addition to decoder layer offload. To isolate
the vision backend, repeat with `--no-mmproj-offload`. For a CPU preprocessing check
without decoding, run `build-a3/bin/test-mtmd-canvas "$MODEL" "$MMPROJ" 16`
(use `4` with the 4× projector).
