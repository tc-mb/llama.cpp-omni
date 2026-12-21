#!/usr/bin/env bash
set -euo pipefail

# This branch builds the in-process O5 app only.
#
# Usage:
#   SIDELAMP_SIGN_IDENTITY="<Apple Development or Developer ID identity>" bash scripts/build-signed-app.sh \
#     [--out <new-or-empty-dir>] [--configuration Debug|Release] [--timestamp|--no-timestamp]

APP_ROOT=$(cd "$(dirname "$0")/.." && pwd)
VOICE_WAV="$APP_ROOT/../../tools/omni/assets/default_ref_audio/default_ref_audio.wav"
APP_ENTITLEMENTS="$APP_ROOT/App/MiniCPM.entitlements"
OUT_DIR=""
CONFIGURATION="Debug"
TIMESTAMP_MODE="auto"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out) OUT_DIR="$2"; shift 2 ;;
        --configuration) CONFIGURATION="$2"; shift 2 ;;
        --timestamp) TIMESTAMP_MODE="on"; shift ;;
        --no-timestamp) TIMESTAMP_MODE="off"; shift ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
    esac
done

case "$CONFIGURATION" in
    Debug|Release) ;;
    *) printf 'Unsupported configuration (expected Debug or Release): %s\n' "$CONFIGURATION" >&2; exit 2 ;;
esac

if [[ -z ${SIDELAMP_SIGN_IDENTITY:-} ]]; then
    printf 'Set SIDELAMP_SIGN_IDENTITY to your Apple Development or Developer ID signing identity.\n' >&2
    exit 2
fi

[[ -f "$VOICE_WAV" ]] || { printf 'Missing bundled reference WAV: %s\n' "$VOICE_WAV" >&2; exit 2; }
[[ -f "$APP_ENTITLEMENTS" ]] || { printf 'Missing app entitlements: %s\n' "$APP_ENTITLEMENTS" >&2; exit 2; }

OUT_DIR=${OUT_DIR:-$(mktemp -d /private/tmp/sidelamp.XXXXXX)}
mkdir -p "$OUT_DIR"
OUT_DIR=$(cd "$OUT_DIR" && pwd)
shopt -s nullglob dotglob
existing=("$OUT_DIR"/*)
shopt -u nullglob dotglob
if (( ${#existing[@]} )); then
    printf 'Choose an empty --out directory: %s\n' "$OUT_DIR" >&2
    exit 2
fi

"$APP_ROOT/scripts/build-xcframework.sh"

xcodebuild -quiet -project "$APP_ROOT/App/MiniCPM.xcodeproj" -scheme MiniCPM -configuration "$CONFIGURATION" \
    -destination 'platform=macOS' -derivedDataPath "$OUT_DIR/DerivedData" \
    -disableAutomaticPackageResolution -skipPackageUpdates CODE_SIGNING_ALLOWED=NO ENABLE_DEBUG_DYLIB=NO build

APP="$OUT_DIR/SideLamp.app"
ditto "$OUT_DIR/DerivedData/Build/Products/$CONFIGURATION/SideLamp.app" "$APP"
if [[ "$TIMESTAMP_MODE" == "on" ]] || [[ "$TIMESTAMP_MODE" == "auto" && "$SIDELAMP_SIGN_IDENTITY" == Developer\ ID\ Application:* ]]; then
    TIMESTAMP_FLAG="--timestamp"
else
    TIMESTAMP_FLAG="--timestamp=none"
fi

SIGN=(codesign --force --sign "$SIDELAMP_SIGN_IDENTITY" "$TIMESTAMP_FLAG")
"${SIGN[@]}" --options runtime \
    --entitlements "$APP_ENTITLEMENTS" \
    "$APP"

codesign --verify --strict --deep "$APP"

entitlements_xml=$(codesign -d --entitlements - --xml "$APP" 2>/dev/null || true)
if grep -qE 'com\.apple\.security\.(app-sandbox|inherit)' <<<"$entitlements_xml"; then
    printf 'Unexpected sandbox/inherit entitlement detected on: %s\n' "$APP" >&2
    exit 1
fi

printf 'Verified signed non-sandbox macOS App (%s): %s\n' "$CONFIGURATION" "$APP"
