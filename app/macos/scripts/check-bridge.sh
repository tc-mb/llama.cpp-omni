#!/usr/bin/env bash
# Uses the XCFramework built by build-xcframework.sh. Optional model argument enables fixture inference.
set -euo pipefail
app=$(cd "$(dirname "$0")/.." && pwd)
args=()
if (( $# )); then
    if [[ $1 == "--multi-model" ]]; then
        if (( $# != 2 )) || [[ ! -d $2 ]]; then
            echo 'Usage: check-bridge.sh [model-directory [1..36]] | --multi-model <models-root>' >&2; exit 2
        fi
        args=("--multi-model" "$(cd -- "$2" && pwd)")
    else
        if (( $# > 2 )) || [[ ! -d $1 ]] || ! [[ ${2:-12} =~ ^([1-9]|[12][0-9]|3[0-6])$ ]]; then
            echo 'Usage: check-bridge.sh [model-directory [1..36]] | --multi-model <models-root>' >&2; exit 2
        fi
        fixture="$app/../../tools/omni/assets/test_case/duplex_omni_test_case/duplex_omni_test_case_"
        args=("$(cd -- "$1" && pwd)" "$fixture" "${2:-12}")
    fi
fi
cd "$app"
xcodebuild -quiet -project App/MiniCPM.xcodeproj -scheme MiniCPM -configuration Debug \
    -destination 'platform=macOS,arch=arm64' -derivedDataPath build/Check \
    -disableAutomaticPackageResolution -skipPackageUpdates CODE_SIGNING_ALLOWED=NO ENABLE_DEBUG_DYLIB=NO \
    'SWIFT_ACTIVE_COMPILATION_CONDITIONS=$(inherited) SIDELAMP_BRIDGE_CHECK' build
work=$(mktemp -d "$app/build/check.XXXXXX")
trap 'rm -rf -- "$work"' EXIT
cd "$work"
"$app/build/Check/Build/Products/Debug/SideLamp.app/Contents/MacOS/SideLamp" ${args[@]+"${args[@]}"}
if [[ -n $(find . -mindepth 1 -print -quit) ]]; then
    echo 'Unexpected files in the live session working directory.' >&2; exit 1
fi
echo 'check: session working directory stayed empty'
