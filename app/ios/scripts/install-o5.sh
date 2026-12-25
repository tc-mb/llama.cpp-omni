#!/usr/bin/env bash
#
#
#   ./app/ios/scripts/install-o5.sh --dry-run
#
#
#
#   Library/Application Support/LComni/Models/o5/audio.gguf      APM
#   Library/Application Support/LComni/Models/o5/tts/*.gguf      talker + projector
#   Library/Application Support/LComni/Models/o5/coreml_minicpmo5_vit_f16_44x24.mlmodelc   44x24 / 66 token
#   Documents/fixture/duplex_omni_test_case_NNNN.{wav,jpg}
#
#
#   xcrun devicectl device process launch --device <udid> --console com.tianchi.Comni -- \
#       -duplex-selftest 40 -duplex-fixture fixture/duplex_omni_test_case_ 36 \
#       -moe-slot-bank 192 -moe-decode-window 48 -moe-prefill-resident 48
set -euo pipefail

BUNDLE_ID="com.tianchi.Comni"
MODEL_ID="o5"
MODELS_ROOT="Library/Application Support/LComni/Models"

SRC_O5="${HOME}/model/.ms-temp/o5"
SRC_TTS_Q4="${HOME}/model/.o5-deploy"
SRC_ENC="${HOME}/code/project/o5/ane/vision/coreml_minicpmo5_vit_f16_44x24.mlmodelc"
SRC_DIT="${HOME}/code/project/o5/ane/ane_o5_t2w_dit_f16_chunk56_cache396.mlmodelc"
SRC_FIX="${HOME}/code/tc_mb/cpp-omni/tools/omni/assets/test_case/duplex_omni_test_case"
SRC_REF_AUDIO="${HOME}/code/tc_mb/cpp-omni/tools/omni/assets/default_ref_audio/default_ref_audio.wav"

DEVICE=""
MODEL="p192"
SKIP_LLM=0
SKIP_FIXTURE=0
DRY=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --device|-d) DEVICE="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --skip-llm) SKIP_LLM=1; shift ;;
        --skip-fixture) SKIP_FIXTURE=1; shift ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) sed -n '2,30p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 1 ;;
    esac
done

case "${MODEL}" in
    s5)   LLM_SRC="${SRC_O5}/MiniCPM-o-5-IQ2S-p192-s5-LES.gguf"; BANK=192; QUANT="IQ2_S experts (gate/up/down), Q3_K/Q4_K non-experts" ;;
    p192) LLM_SRC="${SRC_O5}/MiniCPM-o-5-Q3mix-p192-LES.gguf";    BANK=192; QUANT="Q3_K experts gate/up, Q4_K down, Q6_K embd" ;;
    p45)  LLM_SRC="${SRC_O5}/MiniCPM-o-5-Q3mix-p45-LES.gguf";     BANK=256; QUANT="Q3_K experts gate/up, Q4_K down, Q6_K embd" ;;
    *) echo "error: --model must be s5, p192 or p45" >&2; exit 1 ;;
esac

if [[ -z "${DEVICE}" ]]; then
    # Prefer a device that is actually attached over USB: `xctrace` only lists reachable
    # hardware, while `devicectl` also lists wireless pairings that are asleep. Data
    # transfer to a sleeping pairing either fails or crawls, and 17 GB makes that matter.
    USBN="$(xcrun xctrace list devices 2>/dev/null \
        | sed -n '/^== Devices ==/,/^== Devices Offline ==/p' \
        | grep -oE '[0-9A-F]{8}-[0-9A-F]{16}' | grep -v '^DB4C4562' | head -n1 || true)"
    if [[ -n "${USBN}" ]]; then
        DEVICE="${USBN}"
    else
        DEVICE="$(xcrun devicectl list devices 2>/dev/null \
            | grep -E "available \(paired\)" | grep -v simulated | head -n1 \
            | grep -oE "[0-9A-F]{8}-[0-9A-F]{16}" || true)"
        [[ -n "${DEVICE}" ]] || { echo "error: no paired device; pass --device <udid>" >&2; exit 1; }
        echo "warn    : no USB device; using a wireless pairing (slow for 17 GB)" >&2
    fi
fi
echo "device  : ${DEVICE}"
echo "model   : ${MODEL} (bank ${BANK})"

for p in "${LLM_SRC}" "${SRC_ENC}" "${SRC_FIX}"; do
    [[ -e "$p" ]] || { echo "error: missing source: $p" >&2; exit 1; }
done
[[ -d "${SRC_DIT}" ]] || { echo "error: missing DiT ANE model: ${SRC_DIT}" >&2; exit 1; }
[[ -f "${SRC_ENC}/grid.txt" ]] || { echo "error: encoder has no grid.txt" >&2; exit 1; }
echo "encoder : grid $(cat "${SRC_ENC}/grid.txt")"

STAGE="${TMPDIR:-/tmp}/o5-stage"
rm -rf "${STAGE}"
mkdir -p "${STAGE}/tts" "${STAGE}/token2wav-gguf"

link() { ln "$1" "$2" 2>/dev/null || cp "$1" "$2"; }

[[ ${SKIP_LLM} -eq 0 ]] && link "${LLM_SRC}" "${STAGE}/model.gguf"
[[ ${SKIP_LLM} -eq 0 ]] && link "${SRC_O5}/vision/MiniCPM-o-5-vision-F16.gguf" "${STAGE}/mmproj.gguf"
link "${SRC_O5}/audio/MiniCPM-o-5-audio-F16.gguf"    "${STAGE}/audio.gguf"
TTS_MAIN="${SRC_TTS_Q4}/MiniCPM-o-5-tts-Q4_K_M.gguf"
if [[ -f "${TTS_MAIN}" ]]; then
    link "${TTS_MAIN}" "${STAGE}/tts/$(basename "${TTS_MAIN}")"
else
    link "${SRC_O5}/tts/MiniCPM-o-5-tts-F16.gguf" "${STAGE}/tts/MiniCPM-o-5-tts-F16.gguf"
fi
link "${SRC_O5}/tts/MiniCPM-o-5-projector-F16.gguf"  "${STAGE}/tts/MiniCPM-o-5-projector-F16.gguf"
for f in encoder flow_matching flow_extra causal_hift; do
    link "${SRC_O5}/token2wav/${f}.gguf" "${STAGE}/token2wav-gguf/${f}.gguf"
done
PC_SRC="${SRC_TTS_Q4}/prompt_cache.5step.gguf"
[[ -f "${PC_SRC}" ]] || PC_SRC="${SRC_O5}/token2wav/prompt_cache.gguf"
link "${PC_SRC}" "${STAGE}/token2wav-gguf/prompt_cache.gguf"
link "${SRC_REF_AUDIO}" "${STAGE}/default_ref_audio.wav"

rm -rf "${STAGE}/coreml_minicpmo5_vit_f16_44x24.mlmodelc" "${STAGE}/coreml_minicpmo5_vit_f16.mlmodelc"
cp -R "${SRC_ENC}" "${STAGE}/coreml_minicpmo5_vit_f16_44x24.mlmodelc"
rm -rf "${STAGE}/ane_o5_t2w_dit_f16_chunk56_cache396.mlmodelc"
cp -R "${SRC_DIT}" "${STAGE}/ane_o5_t2w_dit_f16_chunk56_cache396.mlmodelc"

cat > "${STAGE}/info.json" <<JSON
{
  "id": "${MODEL_ID}",
  "name": "MiniCPM-o-5_5",
  "spec": "${MODEL}",
  "quantization": "${QUANT}"
}
JSON

echo "staged  : $(du -sh "${STAGE}" | cut -f1) in ${STAGE}"

copy() {
    if [[ ${DRY} -eq 1 ]]; then
        echo "  [dry] $1 -> $2"
        return
    fi
    # `--timeout` is required, not tuning: devicectl has a default overall cap and a
    # 12 GB weight file does not finish inside it. Without this the copy "succeeds",
    # leaves a truncated file, and the app fails much later with a confusing parse error
    # (observed: model.gguf arrived as 1.03 GB, then 7.94 GB).
    xcrun devicectl device copy to \
        --device "${DEVICE}" \
        --domain-type appDataContainer \
        --domain-identifier "${BUNDLE_ID}" \
        --timeout 7200 \
        --source "$1" --destination "$2" >/dev/null
}

echo "copying : ${MODEL_ID}/"
copy "${STAGE}" "${MODELS_ROOT}/${MODEL_ID}"

if [[ ${SKIP_FIXTURE} -eq 0 ]]; then
    echo "copying : fixture/ ($(ls "${SRC_FIX}" | wc -l | tr -d ' ') files)"
    copy "${SRC_FIX}" "Documents/fixture"
fi

echo
echo "done. Launch (Debug build needed: the selftest hooks are compiled out of Release):"
echo "  xcrun devicectl device process launch --device ${DEVICE} --console com.tianchi.Comni -- \\"
echo "      -duplex-selftest 40 -duplex-fixture fixture/duplex_omni_test_case_ 36 \\"
echo "      -moe-slot-bank ${BANK} -moe-decode-window 48 -moe-prefill-resident 48"
