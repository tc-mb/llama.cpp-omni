#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
d=$HOME/minicpm55/perf-hot-v7
cu=/usr/local/cuda-12.8
g++ -std=c++17 -fPIC -O3 -Wall -Wextra -I"$cu"/include -c cache.cpp -o "$d"/cache.o
g++ -shared -Wl,-z,defs "$d"/cache.o "$d"/gpu/hot_kernel.o -L"$cu"/lib64 -lcudart -Wl,-rpath,"$cu"/lib64 -o "$d"/libhot_v6.new.so
mv "$d"/libhot_v6.new.so "$d"/libhot_v6.so
