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
# Inputs:  1 × 3 × 14 × 14336 float32 (the patch strip, scaled to [-1, 1])
# Outputs: 1 × 64 × 2048 float32 (image embeddings, ready for the LLM)
#
# Usage:
#   ./app/ios/scripts/build-vision-ane.sh                    # f32, 1024 patches
#   PRECISION=f16 ./app/ios/scripts/build-vision-ane.sh       # half precision
#   SIDE=24 ./app/ios/scripts/build-vision-ane.sh             # a smaller grid
#
# f32 matches what the earlier LCO models shipped, so it is the known-good baseline.
#
# Measured on an M-series Mac with float32: 235 ms, against 232 ms for the v46 reference
# model — the same, which is the sanity check that this export is equivalent.
#
# A float16 export timed 995 ms on that machine, but that number proves nothing about
# the ANE: macOS does not expose ANE placement through the compute-plan API (a trivial
# conv+linear model also reports zero ANE ops), and `CPU_ANE` and `CPU_ONLY` time the
# same there. The ANE is fp16-native, so half precision may well win on a device — it
# has to be measured on one. Until then f32 is the safe default.
#
# The exporter lives in the LCO ANE workspace, not in this repository: it needs
# torch and coremltools, which have no business in a llama.cpp checkout. Point
# ANE_TOOLS at it if it is somewhere else.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
IOS_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

: "${ANE_TOOLS:=$HOME/code/project/ane/tools/convert}"
: "${MODEL_DIR:=$HOME/model/MiniCPM/MiniCPM-V-4.7-35B-A3B-hf}"
: "${PRECISION:=f32}"
: "${SIDE:=32}"
: "${PYTHON:=python3}"

EXPORTER="${ANE_TOOLS}/export_v47_ane.py"
# The archive of every exported encoder, following the layout of the earlier models
# (`ane_v46/coreml_minicpmv46_vit_all_f32.*` and so on). Kept outside the repository:
# multi-gigabyte derived artefacts, not source.
ANE_ARCHIVE="${ANE_ARCHIVE:-$HOME/code/project/ane/ane/ane_v47}"
# Where the app looks for it inside the bundle.
OUT_DIR="${IOS_DIR}/LComni/VisionANE"

# Archive name follows the earlier models; the bundle copy is renamed to the fixed
# name `LlamaEngine.coremlModelName` looks for, so the app does not care which
# precision or grid was built.
NAME="coreml_minicpmv47_vit_all_${PRECISION}"
BUNDLE_NAME="MiniCPMV47Vision"

[[ -f "${EXPORTER}" ]] || {
    echo "error: exporter not found at ${EXPORTER}" >&2
    echo "       set ANE_TOOLS to the directory holding export_v47_ane.py" >&2
    exit 1
}

# The index.json is the cheapest way to tell "weights present" from "a config-only
# directory that was downloaded halfway".
[[ -f "${MODEL_DIR}/model.safetensors.index.json" ]] || {
    echo "error: ${MODEL_DIR} has no model.safetensors.index.json" >&2
    echo "       the vision tensors live in shards 00002 and 00016 of that model" >&2
    exit 1
}

WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

echo "==> exporting ${PRECISION}, grid ${SIDE}x${SIDE}"
FLAGS=()
[[ "${PRECISION}" == "f32" ]] && FLAGS+=(--f32)
"${PYTHON}" "${EXPORTER}" \
    --model "${MODEL_DIR}" \
    --out "${WORK}/${NAME}.mlpackage" \
    --side "${SIDE}" \
    "${FLAGS[@]+"${FLAGS[@]}"}"

# file the export next to the earlier ones, package and compiled form both
mkdir -p "${ANE_ARCHIVE}"
rm -rf "${ANE_ARCHIVE}/${NAME}.mlpackage" "${ANE_ARCHIVE}/${NAME}.mlmodelc"
cp -R "${WORK}/${NAME}.mlpackage" "${ANE_ARCHIVE}/${NAME}.mlpackage"

echo "==> compiling for the device"
xcrun coremlcompiler compile "${WORK}/${NAME}.mlpackage" "${WORK}"

cp -R "${WORK}/${NAME}.mlmodelc" "${ANE_ARCHIVE}/${NAME}.mlmodelc"
echo "==> ${ANE_ARCHIVE}/${NAME}.mlmodelc"

# The bundle copy is renamed to what `LlamaEngine.coremlModelName` looks for, so the
# app does not have to care which precision or grid was built.
rm -rf "${OUT_DIR}/${BUNDLE_NAME}.mlmodelc"
mkdir -p "${OUT_DIR}"
cp -R "${WORK}/${NAME}.mlmodelc" "${OUT_DIR}/${BUNDLE_NAME}.mlmodelc"

echo "==> ${OUT_DIR}/${BUNDLE_NAME}.mlmodelc"
du -sh "${OUT_DIR}/${BUNDLE_NAME}.mlmodelc"
echo
echo "Rebuild the app so the new resource is picked up:"
echo "  ./app/ios/scripts/run.sh --device"
