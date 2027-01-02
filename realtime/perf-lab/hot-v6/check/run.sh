#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/minicpm55"
out="$PWD/perf-hot-v6/check"
mkdir -p "$out"
cuda=/usr/local/cuda-12.8
model=${HOT_MODEL:-/dev/shm/minicpm-fa6/MiniCPM-o-5_5-Q4_K_M.gguf}
if [[ ! -s "$model" ]];then model=/mnt/d/llama-omni-models/MiniCPM-o-5_5-gguf/MiniCPM-o-5_5-Q4_K_M.gguf;fi
export LD_LIBRARY_PATH="$PWD/perf-pool:$PWD/perf-glue/fusion:$PWD/build/bin:$cuda/lib64:/usr/lib/wsl/lib"
args=(-O3 -std=c++17 -Ipartial/ggml/include "$src/check.cpp" -Lbuild/bin -lggml-cpu -lggml-base)
case "${1:-cpu}" in
  build)
    g++ "${args[@]}" -o "$out/check_cpu"
    g++ "${args[@]}" -DWITH_GPU -I"$cuda/include" -L"$cuda/lib64" -lcudart -ldl -o "$out/check_gpu"
    ;;
  cpu) exec "$out/check_cpu" "$model" ;;
  gpu) exec "$out/check_gpu" "$model" "${HOT_LIB:-$PWD/perf-hot-v6/libhot_v6.so}" "${2:-20}" ;;
  *) echo 'usage: bash run.sh build|cpu|gpu [repetitions]' >&2;exit 2 ;;
esac
