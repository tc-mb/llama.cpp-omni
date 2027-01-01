#!/bin/bash
set -euo pipefail
p="$(cd "$(dirname "$0")" && pwd)"
Q6_COMPILE_ONLY=1 bash "$p/check.sh" "${1:-v7}"
cd "$HOME/minicpm55"
out="$PWD/perf-hot-v7/cpu-alt/${1:-v7}"
export LD_LIBRARY_PATH="$out:$PWD/perf-glue/fusion:$PWD/build/bin"
export Q6_THREADS=10 Q6_REPS=41 OMNI_V7_CPU=1
for i in 1 2 3; do
 Q6_ROUTES="$PWD/perf-hot-v7/cpu/ids0.bin" "$out/check" /dev/shm/minicpm-fa6/MiniCPM-o-5_5-Q4_K_M.gguf > "$p/trace-$i.csv"
 "$out/check" /dev/shm/minicpm-fa6/MiniCPM-o-5_5-Q4_K_M.gguf > "$p/random-$i.csv"
done
