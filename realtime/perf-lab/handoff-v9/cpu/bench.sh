#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
r=$HOME/minicpm55
d=$r/perf-handoff-v9/cpu
export LD_LIBRARY_PATH="$d:$r/perf-glue/fusion:$r/build/bin"
export OMNI_V7_CPU=13 H7_Q6=1 GGML_CPU_MINICPM_VNNI=1
if [[ "${1:-}" == build ]];then
g++ -std=c++17 -O3 -I"$r/partial/ggml/include" bench.cpp "$d/libggml-cpu.so.0" "$r/perf-glue/fusion/libggml-base.so.0" -o "$d/bench"
exit 0
fi
model=/dev/shm/minicpm-fa6/MiniCPM-o-5_5-Q4_K_M.gguf
if [[ ! -s "$model" ]];then model="$r/cua-run/weights/MiniCPM-o-5_5-Q4_K_M.gguf";fi
"$d/bench" "$model"
