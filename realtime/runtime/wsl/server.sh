#!/bin/bash
set -eu
if [[ -z "${OMNI_LAYERS:-}" ]]; then
    exec bash "$HOME/minicpm55/launch.sh"
fi
cd ~/minicpm55/partial
model=/mnt/d/llama-omni-models/MiniCPM-o-5_5-gguf/MiniCPM-o-5_5-Q4_K_M.gguf
test -s "$model"
mkdir -p ../output
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=8
exec ../build/bin/llama-omni-server -m "$model" -ngl "${OMNI_LAYERS:-16}" -c 131072 -b 2048 -ub 512 -t 12 --host 127.0.0.1 --port 19095
