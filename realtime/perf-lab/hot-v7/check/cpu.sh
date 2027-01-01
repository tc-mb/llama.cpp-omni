#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
base=$HOME/minicpm55
out=$base/perf-hot-v7/cpu/packed6
model=${1:-"$base/cua-run/weights/MiniCPM-o-5_5-Q4_K_M.gguf"}
test -s "$model"
export LD_LIBRARY_PATH="$out:$base/perf-glue/fusion:$base/build/bin"
g++ -std=c++17 -O3 -I"$base/partial/ggml/include" ../cpu/check.cpp "$out/libggml-cpu.so.0" "$base/perf-glue/fusion/libggml-base.so.0" -o "$out/check"
H7_CROSS=1 "$out/check" "$model"
