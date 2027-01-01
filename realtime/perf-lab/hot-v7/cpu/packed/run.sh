#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$HOME/minicpm55
out=$base/perf-hot-v7/cpu/packed6
model=${1:-"$here/../../../../MiniCPM-o-5_5-gguf/MiniCPM-o-5_5-Q4_K_M.gguf"}
test -s "$model"
export HV7_BASE="$base/perf-hot-v7/cpu"
export LD_LIBRARY_PATH="$out:$base/perf-glue/fusion:$base/build/bin"
export H7_Q6=1
g++ -std=c++17 -O3 -I"$base/partial/ggml/include" "$here/bench_pack.cpp" "$out/libggml-cpu.so.0" "$base/perf-glue/fusion/libggml-base.so.0" -o "$out/bench_pack"
"$out/bench_pack" "$model"
