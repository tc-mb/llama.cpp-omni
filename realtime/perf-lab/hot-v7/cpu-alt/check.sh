#!/bin/bash
set -eu
p="$(cd "$(dirname "$0")" && pwd)"
cd "$HOME/minicpm55"
out="$PWD/perf-hot-v7/cpu-alt/${1:-v7}"
export LD_LIBRARY_PATH="$out:$PWD/perf-glue/fusion:$PWD/build/bin"
g++ -std=c++17 -O3 -Ipartial/ggml/include "$p/check.cpp" "$out/libggml-cpu.so.0" "$PWD/perf-glue/fusion/libggml-base.so.0" -o "$out/check"
if [ "${Q6_COMPILE_ONLY:-0}" = 1 ]; then exit 0;fi
OMNI_V7_CPU=1 "$out/check" /dev/shm/minicpm-fa6/MiniCPM-o-5_5-Q4_K_M.gguf
