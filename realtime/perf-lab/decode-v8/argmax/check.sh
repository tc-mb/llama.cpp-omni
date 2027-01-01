#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
src="$HOME/minicpm55/partial/tools/omni"
out="$HOME/minicpm55/perf-decode-v8/argmax"
mkdir -p "$out"
g++ -std=c++17 -O3 -DNDEBUG -I"$src" check.cpp "$src/omni_fc_protocol.cpp" -o "$out/check"
"$out/check"
