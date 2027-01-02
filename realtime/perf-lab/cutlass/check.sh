#!/bin/bash
set -euo pipefail
cd "$HOME/minicpm55"
export LD_LIBRARY_PATH="$PWD/perf-cutlass:$PWD/build/bin:/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib"
export GGML_CUDA_MINICPM_MMQ=16
model=/mnt/d/llama-omni-models/pruned-lt05/MiniCPM-o-5_5-Q4_K_M-pruned-lt05-7038.gguf
exec perf-cutlass/check "$model" "${1:-quick}"
