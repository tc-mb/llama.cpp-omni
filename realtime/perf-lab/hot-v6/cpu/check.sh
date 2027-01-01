#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$HOME/minicpm55
out=$base/perf-hot-v6/cpu
model=${1:-"$here/../../../MiniCPM-o-5_5-gguf/MiniCPM-o-5_5-Q4_K_M.gguf"}
test -s "$model"
export LD_LIBRARY_PATH="$out:$base/perf-glue/fusion:$base/build/bin"
g++ -std=c++17 -O3 -I"$base/partial/ggml/include" "$here/check.cpp" "$out/libggml-cpu.so.0" "$base/perf-glue/fusion/libggml-base.so.0" -o "$out/check"
"$out/check" "$model"
