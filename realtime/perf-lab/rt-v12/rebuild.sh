#!/bin/bash
# Reuse v8's decoder and CPU kernels, the v7 CUDA kernels and v11's GDN state read.
set -euo pipefail
cd "$(dirname "$0")"
r=$HOME/minicpm55
mkdir -p "$r/perf-rt-v12"
exec 8>"$r/instance.lock"
flock -n 8
exec 9>"$r/pruned-lt05/runtime.lock"
flock -n 9
test -s "$r/perf-decode-v8/omni.cpp"
test -s "$r/perf-decode-v8/cpu/libggml-cpu.so.0"
test -s "$r/perf-hot-v7/gpu/hot_kernel.o"
python3 -B ../sm-v11/gdn/build.py
python3 -B build.py
python3 -B cache.py
bash budget_test.sh
