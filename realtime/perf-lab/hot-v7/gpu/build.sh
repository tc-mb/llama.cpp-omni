#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
d=$HOME/minicpm55/perf-hot-v7/gpu
mkdir -p "$d"
nvcc=${NVCC:-/usr/local/cuda-12.8/bin/nvcc}
"$nvcc" -std=c++17 -O3 --ftz=false --prec-div=true --prec-sqrt=true --fmad=false \
    -Xcompiler=-fPIC -arch=sm_89 -Xptxas=-v -lineinfo -c "$here/hot_kernel.cu" -o "$d/hot_kernel.new.o"
mv "$d/hot_kernel.new.o" "$d/hot_kernel.o"
nm -g --defined-only "$d/hot_kernel.o" | grep ' T hot_v6_launch'
nm -g --defined-only "$d/hot_kernel.o" | grep ' T hot_v7_pack'
