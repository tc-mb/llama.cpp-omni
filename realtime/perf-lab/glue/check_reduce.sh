#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/minicpm55"
out=$PWD/perf-glue/fusion
export LD_LIBRARY_PATH="$out:$PWD/perf-pool:$PWD/build/bin"
g++ -O3 -DNDEBUG -std=gnu++17 -fopenmp -Ipartial/ggml/src -Ipartial/ggml/include \
    "$here/check_reduce.cpp" perf-pool/libggml-cpu.so.0 "$out/libggml-base.so.0" \
    -o "$out/check_reduce"
"$out/check_reduce"
