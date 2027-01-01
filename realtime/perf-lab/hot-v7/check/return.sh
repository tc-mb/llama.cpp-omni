#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cu=/usr/local/cuda-12.8
d=$HOME/minicpm55/perf-hot-v7
g++ -O3 -ffp-contract=off -std=c++17 -I"$cu/include" return.cpp -L"$d" -lhot_v6 -L"$cu/lib64" -lcudart -Wl,-rpath,"$d:$cu/lib64" -o "$d/check_return"
"$d/check_return"
