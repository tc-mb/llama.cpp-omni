#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# != 1 || ! $1 =~ ^(base|off|view|pair|both)$ ]]; then exit 2; fi
variant="$1"
# Use same lock and idle checks as the two microbenchmarks.
set --
source ./run.sh
gpu_ready
ulimit -c 0
export LD_LIBRARY_PATH="$r/perf-hot-v7:$r/perf-hot-v7/cpu/packed6:$r/perf-hot-v6:$r/perf-hot-v6/cpu:$r/perf-head5:$r/perf-gdn5:$r/perf-glue/fusion:$r/perf-pool:$r/build/bin:/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib"
if [[ $variant != base ]];then export LD_LIBRARY_PATH="$x/gdn:$x:$LD_LIBRARY_PATH";fi
export OMP_NUM_THREADS=8 CPM_CUDA_GRAPHS=128 OMNI_DENSE4=2 OMNI_GDN5=1
export GGML_CUDA_MINICPM_MMQ=16 GGML_CUDA_MINICPM_CUTLASS=109 GGML_CUDA_MINICPM_TOPK=1
export GGML_MINICPM_ASYNC=1 GGML_MINICPM_FUSE=1 GGML_MINICPM_REDUCE=1
export H6_PLAN=$r/perf-hot-v6/two.tsv H6_MIN=2 H6_LIMIT=8 H6_BALANCED=0 H7_PACK=0 H6_TRACE=1
export OMNI_GDN_VIEW=0 OMNI_GDN_VIEW_TRACE=1 H11_PAIR=0 H11_TRACE=1
if [[ $variant == view || $variant == both ]]; then export OMNI_GDN_VIEW=1; fi
if [[ $variant == pair || $variant == both ]]; then export H11_PAIR=1; fi
f="$x/probe-$variant"
if [[ -n ${SM11_TIME:-} ]];then
    [[ $SM11_TIME =~ ^[1-4]$ ]]
    export H7_PROFILE=1 OMNI_GDN_VIEW_TRACE=0 H11_TRACE=0
    f="$x/timed-$SM11_TIME-$variant"
else
    unset SM11_TIME H7_PROFILE
fi
ldd "$x/probe" >"$f.libs"
grep -E 'libhot|libllama|libggml-cuda|ggml-base|ggml-cpu' "$f.libs"
"$x/probe" /dev/shm/minicpm-fa6/MiniCPM-o-5_5-Q4_K_M.gguf "$f.bin" >"$f.csv" 2>"$f.log" &
child=$!
while kill -0 "$child" 2>/dev/null; do
    sleep .45
    if [[ -n $(ss -Hnt state established '( sport = :19095 )') ]]; then
        echo 'Live session started, stopping the isolated probe.' >&2
        kill -TERM "$child" || true
        wait "$child" || true
        exit 3
    fi
done
wait "$child" || { tail -10 "$f.log"; exit 1; }
wc -l "$f.csv"
grep -E 'gdn11|hot6.*frame=' "$f.log" |tail -7 || true
grep -c 'pair11' "$f.log" || true
sha256sum "$f.bin"
