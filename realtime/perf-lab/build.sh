#!/usr/bin/env bash
# Build private libraries from matching llama.cpp-omni build objects in WSL.
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/usr/local/cuda-12.8/bin:$PATH
python3 build_pool.py
python3 kernels/build.py
python3 fc/build.py
python3 fc/test_cpu.py
root=$HOME/minicpm55
export LD_LIBRARY_PATH="$root/perf-kernels:$root/perf-fc:$root/perf-pool:$(realpath ../pruned-lt05):$root/build/bin:/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib"
deps=$(ldd -r "$root/build/bin/llama-omni-server")
echo "$deps" | grep -E 'libggml-|libllama\.so|libomni\.so'
if grep -E 'not found|undefined symbol' <<< "$deps"; then exit 1; fi
for path in "$root/perf-pool/libggml-cpu.so.0" "$root/perf-kernels/libggml-cuda.so.0" \
            "$root/perf-fc/libomni.so" "$(realpath ../pruned-lt05)/libllama.so.0"; do
    grep -Fq "$path" <<< "$deps" || exit 2
done
