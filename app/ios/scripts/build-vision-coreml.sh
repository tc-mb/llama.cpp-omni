#!/usr/bin/env bash
#
# Build the CoreML vision encoder that runs on the Apple Neural Engine, and put it
# where the app expects it.
#
# The encoder covers the whole visual tower — patch embedding, 27 SigLIP layers, the
# window-attention merger and the final projection — so on the phone it replaces the
# ggml vision graph entirely. Without this file the app still works; it just runs
# that graph on Metal, which is several times slower and shares the GPU with the LLM.
#
# Inputs:  1 × 3 × 14 × 14336 (the patch strip, scaled to [-1, 1]; the C bridge converts
#          to whatever element type the model was built with)
# Outputs: 1 × 64 × 2048 (image embeddings, ready for the LLM)
#
# Usage:
#   ./app/ios/scripts/build-vision-coreml.sh                    # f16, 1024 patches
#   PRECISION=f32 ./app/ios/scripts/build-vision-coreml.sh       # float32, CPU only
#   SIDE=24 ./app/ios/scripts/build-vision-coreml.sh             # a smaller grid
#
# Use float16. The Neural Engine is fp16-native, and a float32 graph does not reach it at all:
# `CPU_AND_NE` and `CPU_ONLY` time f32 identically on macOS (121 ms vs 122 ms for this
# tower, 232 vs 235 for the v46 reference), because CoreML leaves the whole thing on
# the CPU rather than convert it. f32 was never a Neural Engine encoder, only a CPU one.
#
# With f16 the timings on an M-series Mac are:
#
#   CPU_ONLY         122 ms
#   CPU_and_NE       105 ms      <- on the Neural Engine, and faster than the CPU
#   CPU_and_GPU       42 ms      <- GPU wins on wall clock, but shares the GPU with the
#                                  LLM, which is the thing this encoder exists to avoid
#
# Getting to that 105 ms took one real fix, in the exporter rather than here: the
# vit_merger's window attention must be a masked full-length attention, not 256 separate
# four-token sequences. Both compute the same thing and cost the same on the CPU, but the
# batched form — 256 batches of 16 heads of 4x4 matrices — cannot be scheduled there
# and took 642 ms against 80 ms for the masked form on a slice, 995 ms against 105 ms on
# the whole tower. If a future export regresses to several hundred milliseconds on
# `CPU_AND_NE` while `CPU_ONLY` is unchanged, look for batched tiny matmuls like that one.
#
# `MLComputePlan` is not a way to check placement on macOS: it reports UNKNOWN for about
# 60% of a program's ops and CPU for the rest, including for graphs that demonstrably run
# on the Neural Engine. Compare `CPU_ONLY` against `CPU_and_NE` instead — if they are
# equal, it is not being used.
#
# Accuracy, which is the reason to think twice about the Neural Engine here. Against the same
# weights in fp32, on an image with both smooth shading and hard edges:
#
#   f16 on the NE    relative L2 3.7%    cosine 0.99907
#   f16 on the GPU   relative L2 0.28%   cosine 0.99999
#   input quantised to 8 bits (for scale) 0.65%
#
# The GPU error is below what the model itself does to an 8-bit image, so it is
# effectively exact; the Neural Engine error is several times larger, so it is real.
# It comes from one specific thing and is not a tuning problem: CoreML fuses a
# projection with the activation that follows it into a single kernel whose epilogue
# accumulates in fp16. The same projection with no activation is as accurate as the GPU
# (0.023%), and the activation on its own is as accurate as the GPU (0.036%), but the
# pair is about 26x worse — and stays that way if the activation is rewritten (erf, tanh,
# sigmoid), the projection is chunked or written as a 1x1 convolution, or a barrier the
# optimiser cannot fold is placed between them.
#
# So the encoder has two honest modes, selected at load time by
# `mtmd_context_params.coreml_compute_units`: the Neural Engine leaves the GPU to the LLM and
# costs accuracy; the GPU is both faster and more accurate on a Mac but competes with
# the LLM. Which one wins on a phone has to be measured on a phone.
#
# The exporter lives in the LCO CoreML workspace, not in this repository: it needs
# torch and coremltools, which have no business in a llama.cpp checkout. Point
# COREML_TOOLS at it if it is somewhere else.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
IOS_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

: "${COREML_TOOLS:=$HOME/code/project/ane/tools/convert}"
: "${MODEL_DIR:=$HOME/model/MiniCPM/MiniCPM-V-4.7-1B-gguf/mmproj-model-f16.gguf}"
: "${PRECISION:=f16}"
: "${SIDE:=32}"
: "${PYTHON:=python3}"

EXPORTER="${COREML_TOOLS}/export_v47_ane.py"
# The archive of every exported encoder, following the layout of the earlier models
# (`ane_v46/coreml_minicpmv46_vit_all_f32.*` and so on). Kept outside the repository:
# multi-gigabyte derived artefacts, not source.
COREML_ARCHIVE="${COREML_ARCHIVE:-$HOME/code/project/ane/ane/ane_v47}"
# Where the app looks for it inside the bundle.
# Outside `LComni/`: that folder is a synced group, so a file under it ships in the app.
OUT_DIR="${IOS_DIR}/VisionCoreML"

# Archive name follows the earlier models; the bundle copy is renamed to the fixed
# name `LlamaEngine.coremlModelName` looks for, so the app does not care which
# precision or grid was built.
NAME="coreml_minicpmv47_vit_all_${PRECISION}"
BUNDLE_NAME="MiniCPMV47Vision"

[[ -f "${EXPORTER}" ]] || {
    echo "error: exporter not found at ${EXPORTER}" >&2
    echo "       set COREML_TOOLS to the directory holding export_v47_ane.py" >&2
    exit 1
}

# The index.json is the cheapest way to tell "weights present" from "a config-only
# directory that was downloaded halfway".

[[ -f "${MODEL_DIR}" ]] || {
    echo "error: ${MODEL_DIR} does not exist" >&2
    echo "       point MODEL_DIR at an mmproj GGUF (the vision tower itself)" >&2
    exit 1
}

WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

echo "==> exporting ${PRECISION}, grid ${SIDE}x${SIDE}"
FLAGS=()
[[ "${PRECISION}" == "f32" ]] && FLAGS+=(--f32)
"${PYTHON}" "${EXPORTER}" \
    --mmproj "${MODEL_DIR}" \
    --pos-mode input \
    --out "${WORK}/${NAME}.mlpackage" \
    --side "${SIDE}" \
    "${FLAGS[@]+"${FLAGS[@]}"}"

# file the export next to the earlier ones, package and compiled form both
mkdir -p "${COREML_ARCHIVE}"
rm -rf "${COREML_ARCHIVE}/${NAME}.mlpackage" "${COREML_ARCHIVE}/${NAME}.mlmodelc"
cp -R "${WORK}/${NAME}.mlpackage" "${COREML_ARCHIVE}/${NAME}.mlpackage"

echo "==> compiling for the device"
xcrun coremlcompiler compile "${WORK}/${NAME}.mlpackage" "${WORK}"

cp -R "${WORK}/${NAME}.mlmodelc" "${COREML_ARCHIVE}/${NAME}.mlmodelc"
echo "==> ${COREML_ARCHIVE}/${NAME}.mlmodelc"

# The bundle copy is renamed to what `LlamaEngine.coremlModelName` looks for, so the
# app does not have to care which precision or grid was built.
rm -rf "${OUT_DIR}/${BUNDLE_NAME}.mlmodelc"
mkdir -p "${OUT_DIR}"
cp -R "${WORK}/${NAME}.mlmodelc" "${OUT_DIR}/${BUNDLE_NAME}.mlmodelc"

echo "==> ${OUT_DIR}/${BUNDLE_NAME}.mlmodelc"
du -sh "${OUT_DIR}/${BUNDLE_NAME}.mlmodelc"
echo
echo "Not copied into the app: a derived gigabyte does not belong in an install. Ship it to"
echo "the model folder on the device (or the hub) instead; see docs/vision-npu.md."
