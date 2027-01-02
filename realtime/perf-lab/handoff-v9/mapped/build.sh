#!/usr/bin/env bash
# Build just the handoff helper against the same shared runtime as v8.
set -euo pipefail
cd "$(dirname "$0")"
out="$HOME/minicpm55/perf-handoff-v9/mapped"
cuda="${H9_CUDA_ROOT:-/usr/local/cuda-12.8}"
mkdir -p "$out"
tmp=$(mktemp "$out/.libh9_mapped.XXXXXXXX")
trap 'rm -f -- "$tmp"' EXIT
"$cuda/bin/nvcc" -std=c++17 -O3 -arch=sm_89 --shared --cudart=shared \
    -Xcompiler=-fPIC,-fvisibility=hidden -L"$cuda/lib64/stubs" -lcuda \
    -Xlinker=-rpath -Xlinker="$cuda/lib64" -Xlinker=-z -Xlinker=defs \
    pull.cu -o "$tmp"
nm -D --defined-only "$tmp" | awk '$3 == "h9_pull" { found=1 } END { exit !found }'
chmod 755 "$tmp"
mv -f -- "$tmp" "$out/libh9_mapped.so"
printf 'Built %s\n' "$out/libh9_mapped.so"
