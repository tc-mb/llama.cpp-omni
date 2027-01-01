#!/bin/bash
set -euo pipefail
cd ~/minicpm55
mkdir -p pruned-lt05

export PATH=/usr/local/cuda-12.8/bin:$PATH
cmake -S partial -B build -G "Unix Makefiles" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DGGML_NATIVE=ON -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_COMMIT=de250a94 -DLLAMA_BUILD_NUMBER=1 > configure.log 2>&1
cmake --build build --target llama-omni-server -j10 > build.log 2>&1
