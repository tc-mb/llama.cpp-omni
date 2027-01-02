#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/minicpm55"
out="$PWD/perf-sm-v11/gdn"
export LD_LIBRARY_PATH="$PWD/perf-hot-v7:$PWD/perf-hot-v7/cpu/packed6:$PWD/perf-hot-v6:$PWD/perf-hot-v6/cpu:$PWD/perf-head5:$PWD/perf-gdn5:$PWD/perf-glue/fusion:$PWD/perf-pool:$PWD/build/bin:/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib"
case "$1" in
    build)
        mkdir -p "$out"
        c++ -O3 -std=c++17 -Wall -Wextra -Ipartial/ggml/include "$here/check.cpp" \
            perf-gdn5/libggml-cuda.so.0 perf-hot-v7/libggml-base.so.0 \
            "-Wl,-rpath-link,$LD_LIBRARY_PATH" -o "$out/check"
        ;;
    run)
        export OMNI_GDN5=1
        exec "$out/check"
        ;;
    *) echo "bash check.sh build|run" >&2; exit 2 ;;
esac
