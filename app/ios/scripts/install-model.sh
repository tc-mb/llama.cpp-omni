#!/usr/bin/env bash
#
# Copy a GGUF model straight into the app's container, so the app runs it with no download.
# This is the fastest loop while the engine or the UI is being worked on.
#
#   ./app/ios/scripts/install-model.sh                     # the built-in MiniCPM-V 4.7 1B, from ~/model
#   ./app/ios/scripts/install-model.sh -d "iPhone 18 Pro"  # another simulator
#   ./app/ios/scripts/install-model.sh ~/some/folder       # any folder holding .gguf files
#   ./app/ios/scripts/install-model.sh -d <udid> --device  # a real device, needs a devicectl pairing
#
# The folder is flattened to the layout the store expects:
#
#   <container>/Library/Application Support/LComni/Models/<id>/model.gguf
#                                                            mmproj.gguf
#                                                            info.json
#
# Re-installing replaces the files in place; the app picks the model up on its next launch.
set -euo pipefail

BUNDLE_ID="com.tianchi.Comni"
DEFAULT_SOURCE="${HOME}/model/MiniCPM/MiniCPM-V-4.7-1B-gguf"
DEFAULT_ID="minicpm-v-4.7-1b"
DEFAULT_NAME="MiniCPM-V 4.7 1B"
DEFAULT_SPEC="Q4_K_M"

DEVICE="booted"
ON_DEVICE=0
SOURCE=""
MODEL_ID=""
MODEL_ID_ARG=""
MODEL_NAME=""
MODEL_SPEC=""
MODEL_FILE_ARG=""
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        -d|--device-id) DEVICE="$2"; shift 2 ;;
        --device)
            ON_DEVICE=1
            shift
            # A UDID or a name may follow; a folder argument must not be mistaken for one.
            if [[ $# -gt 0 && ! "$1" =~ ^- ]]; then
                if [[ "$1" =~ ^[0-9A-Fa-f]{8}-[0-9A-Fa-f]{16}$ || ( -d "$1" && ! -e "$1" ) ]]; then
                    DEVICE="$1"; shift
                fi
            fi
            ;;
        --id) MODEL_ID="$2"; MODEL_ID_ARG="$2"; shift 2 ;;
        --name) MODEL_NAME="$2"; shift 2 ;;
        --spec) MODEL_SPEC="$2"; shift 2 ;;
        --file) MODEL_FILE_ARG="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) sed -n '2,20p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) SOURCE="$1"; shift ;;
    esac
done

[[ -n "${SOURCE}" ]] || SOURCE="${DEFAULT_SOURCE}"

if [[ ! -d "${SOURCE}" ]]; then
    echo "error: no such folder: ${SOURCE}" >&2
    exit 1
fi

# The weight file is the biggest .gguf that is not a projector.
# Several quants in one folder is normal, and taking the biggest one silently picks the wrong model:
# the folder this project ships holds both a stock Q4_K_M and the 15.5 GB repack whose experts are
# expert-major, so only the repack streams. Prefer the streaming layout, smallest first (its experts
# are read per token, so fewer bytes is faster), and say which file was chosen.
if [[ -n "${MODEL_FILE_ARG}" ]]; then
    MODEL_FILE="${SOURCE}/${MODEL_FILE_ARG}"
    [[ -f "${MODEL_FILE}" ]] || { echo "error: ${MODEL_FILE} does not exist" >&2; exit 1; }
else
    candidates=()
    while IFS= read -r file; do
        candidates+=("${file}")
    done < <(find "${SOURCE}" -maxdepth 1 -name '*.gguf' ! -iname '*mmproj*' 2>/dev/null)

    streaming=()
    for file in "${candidates[@]}"; do
        if head -c 65536 "${file}" | LC_ALL=C grep -aq 'les\.moe\.layout'; then
            streaming+=("${file}")
        fi
    done

    pool=("${candidates[@]}")
    [[ ${#streaming[@]} -gt 0 ]] && pool=("${streaming[@]}")
    if [[ ${#pool[@]} -eq 0 ]]; then
        echo "error: ${SOURCE} holds no .gguf weights" >&2
        exit 1
    fi
    # `ls -S` then tail: the smallest of the pool.
    MODEL_FILE="$(printf '%s\n' "${pool[@]}" | while IFS= read -r f; do printf '%s\t%s\n' "$(stat -f%z "${f}")" "${f}"; done | sort -n | head -n1 | cut -f2-)"
    if [[ ${#pool[@]} -gt 1 ]]; then
        echo "note: ${#pool[@]} weight files; picked $(basename "${MODEL_FILE}") (override with --file)" >&2
    fi
fi
PROJ_FILE="$(find "${SOURCE}" -maxdepth 1 -iname '*mmproj*.gguf' -exec ls -S {} + 2>/dev/null | head -n1)"

if [[ -z "${MODEL_FILE}" ]]; then
    echo "error: ${SOURCE} holds no .gguf weights" >&2
    exit 1
fi

# The default source is the recommended catalog entry, so it keeps that entry's id and the
# picker shows it as already installed instead of as a second, hand-copied model.
if [[ -z "${MODEL_ID}" ]]; then
    if [[ "${SOURCE}" == "${DEFAULT_SOURCE}" ]]; then
        MODEL_ID="${DEFAULT_ID}"
    else
        MODEL_ID="$(basename "${SOURCE}" | tr '[:upper:]' '[:lower:]' | tr '_' '-')"
    fi
fi

# The ids, names and quants the app's catalog publishes, so a folder from ~/model installs as the
# entry the picker already knows instead of as its directory name.
case "$(basename "${SOURCE}")" in
    LCO-MiniCPM-V-4.7-35B-A3B-gguf)
        MODEL_ID="${MODEL_ID_ARG:-minicpm-v-4.7-35b-a3b}"
        MODEL_NAME="${MODEL_NAME:-MiniCPM-V 4.7 35B-A3B}"
        MODEL_SPEC="${MODEL_SPEC:-Q3_K}"
        ;;
    MiniCPM-V-4.7-1B-gguf)
        MODEL_ID="${MODEL_ID_ARG:-minicpm-v-4.7-1b}"
        MODEL_NAME="${MODEL_NAME:-MiniCPM-V 4.7 1B}"
        ;;
esac

# The name and the quant are per model, not global constants: writing the default's values into a
# hand-copied model's info.json labels it as the other model in the picker, and gives two entries the
# same modelID, which is what the store uses to replace one spec with another.
if [[ -z "${MODEL_NAME}" ]]; then
    if [[ "${MODEL_ID}" == "${DEFAULT_ID}" ]]; then
        MODEL_NAME="${DEFAULT_NAME}"
    else
        MODEL_NAME="${MODEL_ID}"
    fi
fi
if [[ -z "${MODEL_SPEC}" ]]; then
    if [[ "${MODEL_ID}" == "${DEFAULT_ID}" ]]; then
        MODEL_SPEC="${DEFAULT_SPEC}"
    else
        # From the file name: the tag is the segment that looks like a quantization, and Q4_K_M is
        # what this project ships unless the file says otherwise.
        MODEL_SPEC="$(basename "${MODEL_FILE}" | grep -oiE 'q[0-9]+(_k(_[a-z]+)?)?' | head -1 | tr '[:lower:]' '[:upper:]')"
        MODEL_SPEC="${MODEL_SPEC:-Q4_K_M}"
    fi
fi
echo "model:     ${MODEL_ID} — ${MODEL_NAME} (${MODEL_SPEC})"

if [[ ${ON_DEVICE} -eq 0 ]]; then
    CONTAINER="$(xcrun simctl get_app_container "${DEVICE}" "${BUNDLE_ID}" data)"
else
    # A device container is not a mountable path: files go over `devicectl`, and only the app's own
    # data domain is writable. Nothing is read back, so the path itself is all that is needed.
    if ! xcrun devicectl device info files --device "${DEVICE}" \
            --domain-type appDataContainer --domain-identifier "${BUNDLE_ID}" >/dev/null 2>&1; then
        echo "error: cannot reach ${BUNDLE_ID} on ${DEVICE}; install and launch it once first" >&2
        exit 1
    fi
    CONTAINER="<device>"
fi

RELATIVE="Library/Application Support/LComni/Models/${MODEL_ID}"
DEST="${CONTAINER}/${RELATIVE}"

echo "weights:   $(basename "${MODEL_FILE}") ($(du -h "${MODEL_FILE}" | cut -f1))"
echo "source:    ${SOURCE}"
echo "dest:      ${DEST}"

if [[ ${DRY_RUN} -eq 1 ]]; then
    echo "dry run:   nothing copied"
    exit 0
fi

if [[ ${ON_DEVICE} -eq 0 ]]; then
    mkdir -p "${DEST}"
    echo "copying    $(basename "${MODEL_FILE}") -> model.gguf"
    cp "${MODEL_FILE}" "${DEST}/model.gguf"
    if [[ -n "${PROJ_FILE}" ]]; then
        echo "copying    $(basename "${PROJ_FILE}") -> mmproj.gguf"
        cp "${PROJ_FILE}" "${DEST}/mmproj.gguf"
    fi
    cat > "${DEST}/info.json" <<EOF
{"name":"${MODEL_NAME}","shortName":"${MODEL_NAME}","modelID":"${MODEL_ID}","specLabel":"轻量","specTag":"${MODEL_SPEC}"}
EOF
    echo
    echo "installed ${MODEL_ID}:"
    ls -lh "${DEST}"
else
    # Staged under the names the store looks for, then moved as one directory: `devicectl` copies
    # the *contents* of --source into --destination, so the staging layout is the final layout.
    STAGE="$(mktemp -d)"
    trap 'rm -rf "${STAGE}"' EXIT
    # Hard link when the volume allows it, so a 15 GB model is not copied twice on the Mac.
    ln "${MODEL_FILE}" "${STAGE}/model.gguf" 2>/dev/null || cp "${MODEL_FILE}" "${STAGE}/model.gguf"
    if [[ -n "${PROJ_FILE}" ]]; then
        ln "${PROJ_FILE}" "${STAGE}/mmproj.gguf" 2>/dev/null || cp "${PROJ_FILE}" "${STAGE}/mmproj.gguf"
    fi
    cat > "${STAGE}/info.json" <<EOF
{"name":"${MODEL_NAME}","shortName":"${MODEL_NAME}","modelID":"${MODEL_ID}","specLabel":"轻量","specTag":"${MODEL_SPEC}"}
EOF
    echo "staged     $(du -sh "${STAGE}" | cut -f1) in ${STAGE}"
    echo "copying to device (this blocks until the transfer finishes)"
    xcrun devicectl device copy to \
        --device "${DEVICE}" \
        --domain-type appDataContainer \
        --domain-identifier "${BUNDLE_ID}" \
        --destination "${RELATIVE}" \
        --source "${STAGE}" 2>&1 | grep -viE "^$|^URL Resources|^File Size|^Last modification|^Permissions|^Extended Attributes" | tail -6
    echo
    echo "on the device:"
    listing="$(xcrun devicectl device info files --device "${DEVICE}" \
        --domain-type appDataContainer --domain-identifier "${BUNDLE_ID}" \
        --subdirectory "Library/Application Support/LComni/Models/${MODEL_ID}" 2>&1)"
    echo "${listing}" | tail -6

    # A transfer interrupted by the device locking or disconnecting exits 0 with a partial file.
    # Left alone that half model shows up as installed and then fails to load, so compare the
    # remote size against the local one and fail loudly instead.
    wanted="$(stat -f%z "${MODEL_FILE}")"
    remote="$(echo "${listing}" | awk '$1 == "model.gguf" { print $4, $5 }')"
    # `devicectl` prints 1024-based units under the GB/MB names, so scale accordingly.
    case "${remote}" in
        *GB) scale=1073741824 ;;
        *MB) scale=1048576 ;;
        *KB) scale=1024 ;;
        *) scale=1 ;;
    esac
    have="$(echo "${remote}" | awk -v s="${scale}" '{ printf "%d", $1 * s }')"
    if [[ -n "${have}" ]] && (( have < wanted * 99 / 100 )); then
        echo "error: model.gguf is ${remote} on the device but $(du -h "${MODEL_FILE}" | cut -f1) locally." >&2
        echo "       The transfer stopped early (device locked or unplugged); re-run this script." >&2
        exit 1
    fi
fi

echo
echo "next: launch the app (no flags needed), or"
if [[ ${ON_DEVICE} -eq 0 ]]; then
    echo "  xcrun simctl launch --console-pty ${DEVICE} ${BUNDLE_ID} -dump-state"
else
    echo "  xcrun devicectl device process launch --device ${DEVICE} ${BUNDLE_ID} --console -a -dump-state"
fi
