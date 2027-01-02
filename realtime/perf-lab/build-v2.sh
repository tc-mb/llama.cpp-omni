#!/usr/bin/env bash
# Build overlays only. Requires the original WSL build + v1 overlays.
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/usr/local/cuda-12.8/bin:$PATH
root=$HOME/minicpm55
test -s "$root/perf-kernels/mmq.cu.o"
test -s "$root/perf-pool/libggml-cpu.so.0"
test -s "$root/perf-fc/omni.cpp"
test -r "${CUTLASS_INCLUDE:-$root/perf-cutlass/cutlass/include}/cutlass/arch/mma_sm61.h"
python3 graph/build.py
python3 topk/build.py
CPM_GRAPH_SRC="$root/perf-graph/ggml-cuda.cu" CPM_TOPK=1 python3 cutlass/build.py
python3 glue/build.py --fusion
python3 defer/build.py
if [[ ${BUILD_AV_PIPELINE:-0} == 1 ]]; then python3 pipeline/build.py; fi
export LD_LIBRARY_PATH="$root/perf-glue/fusion:$root/perf-cutlass:$root/perf-defer:$root/perf-pool:$(realpath ../pruned-lt05):$root/build/bin:/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib"
deps=$(ldd -r "$root/build/bin/llama-omni-server")
echo "$deps" | grep -E 'libggml-|libllama\.so|libomni\.so'
if grep -E 'not found|undefined symbol' <<< "$deps"; then exit 1; fi
for path in "$root/perf-glue/fusion/libggml-base.so.0" "$root/perf-cutlass/libggml-cuda.so.0" \
            "$root/perf-defer/libomni.so" "$root/perf-pool/libggml-cpu.so.0" \
            "$(realpath ../pruned-lt05)/libllama.so.0"; do
    grep -Fq "$path" <<< "$deps" || exit 2
done
