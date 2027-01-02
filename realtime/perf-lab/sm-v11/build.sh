#!/bin/bash
set -eu
cd "$(dirname "$0")"
x=$HOME/minicpm55/perf-sm-v11
mkdir -p "$x"
cu=/usr/local/cuda-12.8
"$cu/bin/nvcc" -std=c++17 -O3 --ftz=false --prec-div=true --prec-sqrt=true --fmad=false -Xcompiler=-fPIC -arch=sm_89 -Xptxas=-v -lineinfo -I../hot-v7/gpu -c pair.cu -o "$x/pair.o" 2>"$x/pair.log"
base=$HOME/minicpm55
sed '/^struct DeviceTest/,$d' ../hot-v6/check/check.cpp >"$x/weights.hpp"
echo '#endif' >>"$x/weights.hpp"
g++ -O3 -std=c++17 -DWITH_GPU -I"$base"/partial/ggml/include -I"$cu/include" -I"$x" bench.cpp "$x/pair.o" -L"$base/build/bin" -lggml-cpu -lggml-base -L"$cu/lib64" -lcudart -ldl -o "$x/bench"
