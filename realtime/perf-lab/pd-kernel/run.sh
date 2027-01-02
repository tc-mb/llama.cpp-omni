#!/usr/bin/env bash
set -eu
cd "$HOME/minicpm55"
export LD_LIBRARY_PATH="$PWD/perf-cutlass:$PWD/build/bin:/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib"
export GGML_CUDA_DISABLE_GRAPHS=1
export GGML_CUDA_MINICPM_CUTLASS=45
export GGML_CUDA_MINICPM_MMQ=16
export GGML_CUDA_MINICPM_LOG=1
export GGML_CUDA_MINICPM_CUTLASS_LOG=1
unset GGML_CUDA_MINICPM_BENCH GGML_CUDA_DISABLE_FUSION
model=/mnt/d/llama-omni-models/pruned-lt05/MiniCPM-o-5_5-Q4_K_M-pruned-lt05-7038.gguf
exec perf-pd-kernel/pd "$model" "$@"
