#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/usr/local/cuda-12.8/bin:$PATH
r="$HOME/minicpm55"
test -s "$r/perf-cutlass/cpm.cu.o"
test -s "$r/perf-defer/omni.cpp"
test -x "$r/perf-pipeline/llama-omni-server" || python3 ../pipeline/build.py
python3 omni.py
python3 cuda.py
export LD_LIBRARY_PATH="$r/perf-stream:$r/perf-glue/fusion:$r/perf-cutlass:$r/perf-pool:$(realpath ../../pruned-lt05):$r/build/bin:/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib"
deps=$(ldd -r "$r/perf-pipeline/llama-omni-server")
echo "$deps" | grep -E 'libggml-|libllama\.so|libomni\.so'
if grep -E 'not found|undefined symbol' <<< "$deps"; then exit 1; fi
for so in libomni.so libggml-cuda.so.0; do grep -Fq "$r/perf-stream/$so" <<< "$deps" || exit 2; done
