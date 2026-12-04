#!/usr/bin/env bash
#
# Build LComni and run it on this Mac (Mac Catalyst), so nobody has to open Xcode.
#
#   ./app/ios/scripts/run.sh                # build and launch the Mac app
#   ./app/ios/scripts/run.sh --build-only   # compile only
#   ./app/ios/scripts/run.sh --sim          # iOS simulator instead
#   ./app/ios/scripts/run.sh --sim "iPhone 17e"
#   ./app/ios/scripts/run.sh --release      # Release instead of Debug
#   ./app/ios/scripts/run.sh --device       # a real iPhone/iPad, the only one connected if omitted
#   ./app/ios/scripts/run.sh --device Ciname   # a named or UDID device
#   ./app/ios/scripts/run.sh -- -open-history   # launch arguments after `--`
#
# The engine framework must already be in place, with a slice for the destination:
#   SLICES="maccatalyst"   ./app/ios/scripts/build-xcframework.sh    # Mac
#   SLICES="ios-sim"       ./app/ios/scripts/build-xcframework.sh    # simulator
#   ./app/ios/scripts/build-xcframework.sh                           # every slice
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
IOS_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PROJECT="${IOS_DIR}/LComni.xcodeproj"
SCHEME="LComni"
BUNDLE_ID="com.tianchi.Comni"
BUILD_DIR="${IOS_DIR}/build"
DERIVED="${BUILD_DIR}/DerivedData"
DEFAULT_SIM="iPhone 18 Pro"

MODE="mac"
CONFIG="Debug"
TARGET=""
BUILD_ONLY=0
LAUNCH_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mac) MODE="mac"; shift ;;
        --sim) MODE="sim"; shift; [[ $# -gt 0 && "$1" != --* && "$1" != -* ]] && { TARGET="$1"; shift; } ;;
        --device) MODE="device"; shift; [[ $# -gt 0 && "$1" != --* && "$1" != -* ]] && { TARGET="$1"; shift; } ;;
        --release) CONFIG="Release"; shift ;;
        --build-only) BUILD_ONLY=1; shift ;;
        --list)
            xcrun simctl list devices available | grep -A3E "iOS (26|27)"
            echo
            echo "physical:"
            xcrun devicectl list devices 2>/dev/null | grep -E "connected" || true
            exit 0
            ;;
        --) shift; LAUNCH_ARGS=("$@"); break ;;
        -h|--help) sed -n '2,18p' "${BASH_SOURCE[0]}"; exit 0 ;;
        -*) echo "unknown argument: $1" >&2; exit 1 ;;
        *) TARGET="$1"; shift ;;
    esac
done

if [[ ! -d "${IOS_DIR}/thirdparty/llama.xcframework" ]]; then
    echo "error: llama.xcframework is missing. Run this first:" >&2
    echo "       ${SCRIPT_DIR}/build-xcframework.sh" >&2
    exit 1
fi

mkdir -p "${BUILD_DIR}"

# ── build ─────────────────────────────────────────────────────────────

if [[ "${MODE}" == "device" ]]; then
    # `xctrace list devices` is the one listing that separates reachable hardware from stale
    # pairings, and it carries the hardware UDID that both xcodebuild and devicectl accept. The
    # `devicectl` table cannot be parsed with awk: device names contain spaces.
    connected_devices() {
        xcrun xctrace list devices 2>/dev/null | sed -n '/^== Devices ==/,/^== Devices Offline ==/p' \
            | grep -oE '^.+ \([0-9A-Fa-f]{8}-[0-9A-Fa-f]{16}\)$' \
            | grep -v '^CMac '
    }

    UDID=""
    if [[ -n "${TARGET}" ]]; then
        if [[ "${TARGET}" =~ ^[0-9A-Fa-f]{8}-[0-9A-Fa-f]{16}$ ]]; then
            UDID="${TARGET}"
        else
            UDID="$(connected_devices | grep -F "${TARGET} (" | grep -oE '[0-9A-Fa-f]{8}-[0-9A-Fa-f]{16}' | head -1)"
        fi
        if [[ -z "${UDID}" ]]; then
            echo "error: '${TARGET}' is not a connected device" >&2
            echo "       ${SCRIPT_DIR}/run.sh --list" >&2
            exit 1
        fi
    else
        COUNT="$(connected_devices | wc -l | tr -d ' ')"
        if [[ "${COUNT}" -eq 0 ]]; then
            echo "error: no device connected; plug one in, unlock it, and trust this Mac" >&2
            exit 1
        elif [[ "${COUNT}" -gt 1 ]]; then
            echo "error: ${COUNT} devices connected; name one:" >&2
            connected_devices | sed 's/^/       /' >&2
            exit 1
        fi
        UDID="$(connected_devices | grep -oE '[0-9A-Fa-f]{8}-[0-9A-Fa-f]{16}' | head -1)"
    fi
    NAME="$(connected_devices | grep -F "${UDID}" | sed 's/ ([0-9.]*) ([0-9A-Fa-f-]*)$//' | head -1)"
    echo "==> device ${NAME:-unknown} (${UDID})"
    TARGET="${UDID}"
    DESTINATION="platform=iOS,id=${UDID}"
    PRODUCT_DIR="${CONFIG}-iphoneos"
elif [[ "${MODE}" == "mac" ]]; then
    DESTINATION="platform=macOS,variant=Mac Catalyst"
    PRODUCT_DIR="${CONFIG}-maccatalyst"
else
    SIM="${TARGET}"
    if [[ -z "${SIM}" ]]; then
        # The app targets iOS 26, so a booted runtime older than that is not a candidate: it builds
        # fine and then fails to install with a deployment-target mismatch.
        SIM="$(xcrun simctl list -j devices booted | python3 -c '
import json, sys
devices = json.load(sys.stdin)["devices"]
for runtime, sims in devices.items():
    if "iOS-26" not in runtime and "iOS-27" not in runtime:
        continue
    for sim in sims:
        if sim.get("state") == "Booted":
            print(sim["name"])
            break
    break
')"
    fi
    if [[ -z "${SIM}" ]]; then
        SIM="${DEFAULT_SIM}"
        echo "==> booting ${SIM}"
        xcrun simctl boot "${SIM}" 2>/dev/null || true
        xcrun simctl bootstatus "${SIM}" -b >/dev/null 2>&1 || sleep 5
    fi
    DESTINATION="platform=iOS Simulator,name=${SIM}"
    PRODUCT_DIR="${CONFIG}-iphonesimulator"
fi

echo "==> building ${SCHEME} for ${DESTINATION}"

set +e
xcodebuild -project "${PROJECT}" -scheme "${SCHEME}" \
    -configuration "${CONFIG}" \
    -destination "${DESTINATION}" \
    -derivedDataPath "${DERIVED}" \
    build 2>&1 | tee "${BUILD_DIR}/last-build.log" \
    | grep -E "error:|warning: [A-Z][a-z]|BUILD (SUCCEEDED|FAILED)"
STATUS=${PIPESTATUS[0]}
set -e

if [[ ${STATUS} -ne 0 ]]; then
    echo "==> build failed; full log: ${BUILD_DIR}/last-build.log" >&2
    exit ${STATUS}
fi

APP="${DERIVED}/Build/Products/${PRODUCT_DIR}/${SCHEME}.app"
if [[ ! -d "${APP}" ]]; then
    echo "error: no app at ${APP}" >&2
    exit 1
fi

if [[ ${BUILD_ONLY} -eq 1 ]]; then
    echo "==> built ${APP}"
    exit 0
fi

# ── install and launch ────────────────────────────────────────────────

if [[ "${MODE}" == "mac" ]]; then
    echo "==> relaunching ${APP}"
    pkill -f "${APP}/Contents/MacOS/${SCHEME}" 2>/dev/null || true
    sleep 0.5
    if [[ ${#LAUNCH_ARGS[@]} -gt 0 ]]; then
        # `open --args` for normal launches; the binary directly when console output is wanted.
        open -n "${APP}" --args "${LAUNCH_ARGS[@]}"
    else
        open -n "${APP}"
    fi
    echo "==> done"
    echo "    console: \"${APP}/Contents/MacOS/${SCHEME}\" | grep SELFTEST"
elif [[ "${MODE}" == "device" ]]; then
    echo "==> installing to ${TARGET}"
    xcrun devicectl device install app --device "${TARGET}" "${APP}" 2>&1 | grep -E "bundleID|error|Error" || true
    if [[ ${#LAUNCH_ARGS[@]} -gt 0 ]]; then
        echo "==> launching with args: ${LAUNCH_ARGS[*]}"
        xcrun devicectl device process launch --device "${TARGET}" --console --terminate-existing \
            "${BUNDLE_ID}" "${LAUNCH_ARGS[@]}"
    else
        echo "==> launching"
        xcrun devicectl device process launch --device "${TARGET}" --terminate-existing "${BUNDLE_ID}"
    fi
    echo "==> done"
    # Observed on iOS 27 with a development build: a devicectl install replaced the data
    # container, taking settings and side-loaded models with it. Say so, because re-copying 15 GB
    # is not something to discover later.
    echo "    note: an install can reset the app container; if models went missing, re-run"
    echo "          ${SCRIPT_DIR}/install-model.sh --device ${TARGET} <folder>"
else
    echo "==> installing to ${SIM}"
    xcrun simctl terminate "${SIM}" "${BUNDLE_ID}" >/dev/null 2>&1 || true
    xcrun simctl install "${SIM}" "${APP}"
    echo "==> launching"
    if [[ ${#LAUNCH_ARGS[@]} -gt 0 ]]; then
        xcrun simctl launch "${SIM}" "${BUNDLE_ID}" "${LAUNCH_ARGS[@]}"
    else
        xcrun simctl launch "${SIM}" "${BUNDLE_ID}"
    fi
    echo "==> done"
    echo "    console: xcrun simctl launch --console-pty '${SIM}' ${BUNDLE_ID}"
fi
