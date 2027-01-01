#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
r=$HOME/minicpm55
x=$r/perf-sm-v11
cu=/usr/local/cuda-12.8
python3 runtime.py
g++ -std=c++17 -O3 -Wall -Wextra -fPIC -I"$cu/include" -I. -I../hot-v7/runtime -c "$x/cache.cpp" -o "$x/cache.o"
g++ -shared -Wl,-z,defs "$x/cache.o" "$x/pair.o" -L"$cu/lib64" -lcudart -Wl,-rpath,"$cu/lib64" -o "$x/libhot_v6.new.so"
mv "$x/libhot_v6.new.so" "$x/libhot_v6.so"
g++ -std=c++17 -O3 -DWITH_GPU -I"$r/partial/ggml/include" -I"$x" -I../hot-v7/runtime -I"$cu/include" mixed.cpp -L"$r/build/bin" -lggml-cpu -lggml-base -L"$cu/lib64" -lcudart -ldl -o "$x/mixed"
g++ -std=c++17 -O3 -I"$r/partial/include" -I"$r/partial/ggml/include" -I../hot-v7/runtime probe.cpp -L"$r/build/bin" -lllama -lggml-cpu -lggml-base -L"$r/perf-hot-v7" -lhot_v6 -Wl,-rpath-link,"$r/build/bin:$r/perf-hot-v7:$cu/lib64" -o "$x/probe"
