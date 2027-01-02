#!/usr/bin/env bash
# Full Q4_K_M. Single-server desktop streaming profile.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
cd "$HOME/minicpm55"
model=MiniCPM-o-5_5-Q4_K_M.gguf
dir=$PWD/cua-run/weights
full=$repo/MiniCPM-o-5_5-gguf
test -s "$dir/$model" && test "$dir/$model" -ef "$full/$model" || exit 2
for part in audio vision; do test -d "$dir/$part" && test "$dir/$part" -ef "$full/$part" || exit 2; done
for part in tts token2wav-gguf token2wav; do test ! -e "$dir/$part" || exit 2; done
test -x perf-pipeline/llama-omni-server
for lib in perf-head5/libomni.so perf-gdn5/libggml-cuda.so.0 perf-glue/fusion/libggml-base.so.0 perf-pool/libggml-cpu.so.0 build/bin/libllama.so.0; do
    test -s "$lib" || { echo "Missing $lib" >&2; exit 2; }
done
ctx=$(tr -d '\r\n' < "$repo/pruned-lt05/context.txt")
[[ $ctx == 32768 ]] || { echo 'Tested for 32768 context only. Check gateway and memory sizing.' >&2; exit 2; }
umask 077
ulimit -c 0
mkdir -p perf-hot-v7 pruned-lt05
exec 8>instance.lock
flock -n 8 || { echo 'Stock backend is running' >&2; exit 1; }
exec 9>pruned-lt05/runtime.lock
flock -n 9 || { echo 'Realtime backend is running' >&2; exit 1; }
if [[ -n $(ss -Hlnt '( sport = :19095 )') ]]; then echo '19095 is in use' >&2; exit 1; fi
for lib in perf-rt-v12/{libomni.so,libhot_v6.so,wide.tsv} perf-decode-v8/cpu/libggml-cpu.so.0 perf-sm-v11/gdn/libllama.so.0; do
    test -s "$lib" || { echo "Missing v12 dependency $lib" >&2; exit 2; }
done
export LD_LIBRARY_PATH="$PWD/perf-rt-v12:$PWD/perf-sm-v11/gdn:$PWD/perf-decode-v8/cpu:$PWD/perf-hot-v7:$PWD/perf-hot-v7/cpu/packed6:$PWD/perf-hot-v6:$PWD/perf-hot-v6/cpu:$PWD/perf-head5:$PWD/perf-gdn5:$PWD/perf-glue/fusion:$PWD/perf-pool:$PWD/build/bin:/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib"
export OMNI_FULL_V5=1 OMP_NUM_THREADS=8 CPM_CUDA_GRAPHS=128
export GGML_CPU_MINICPM_VNNI=1 GGML_CUDA_MINICPM_MMQ=16 GGML_CUDA_MINICPM_CUTLASS=109 GGML_CUDA_MINICPM_TOPK=1
export GGML_MINICPM_ASYNC=1 GGML_MINICPM_FUSE=1 GGML_MINICPM_REDUCE=1
export OMNI_AV_PIPELINE=1 OMNI_BOUNDARY_HEAD=1 OMNI_DENSE4=2 OMNI_FC_BATCH_CLOSE=1
export OMNI_FC_DEFER_IDLE=1 OMNI_GDN5=1 OMNI_WIRE_VERIFY=1
unset OMNI_BENCH_CSV H7_SWEEP H7_PROFILE
export H6_MIN=${H6_MIN:-2} H6_LIMIT=${H6_LIMIT:-8} H6_BALANCED=${H6_BALANCED:-0}
export H7_PACK=${H7_PACK:-0} OMNI_V7_CPU=${OMNI_V7_CPU:-13} H7_Q6=${H7_Q6:-1}
[[ "$H7_PACK" =~ ^[01]$ && "$H7_Q6" =~ ^[01]$ && "$OMNI_V7_CPU" =~ ^(0|1|5|13)$ ]] || exit 2
for lib in perf-hot-v7/{libggml-base.so.0,libhot_v6.so,cpu/packed6/libggml-cpu.so.0}; do test -s "$lib";done
export OMNI_STILL_VIDEO=${OMNI_STILL_VIDEO:-guard} OMNI_STILL_REFRESH=${OMNI_STILL_REFRESH:-8}
[[ "$OMNI_STILL_VIDEO" =~ ^(guard|skip|cache|off)$ ]] || exit 2
unset OMNI_STILL_TEST_FILE OMNI_STILL_TRIAL
unset OMNI_GDN_VIEW_TRACE H8_COUNT OMNI_RT8_TRIAL OMNI_RT8_TEST_PATH H11_TRACE
export OMNI_FULL_RT_V12=1 OMNI_GDN_VIEW=1 H8_CPU=1 OMNI_RT8_FLAGS=3
# The CUDA free value at the seed point is about 2 GiB higher than the
# steady-state free value before subtracting the cache. Leave ~1 GiB beyond
# that observed delta. The old 522-slot floor is retained.
export RT12_AUTO=0 RT12_RESERVE=3072
case "${RT12_CACHE:-auto}" in
    auto) export H6_PLAN="$PWD/perf-rt-v12/wide.tsv" RT12_AUTO=1;;
    two) export H6_PLAN="$PWD/perf-hot-v6/two.tsv";;
    *) echo "RT12_CACHE must be auto or two" >&2; exit 2;;
esac
test -s "$H6_PLAN"
cpu=29
echo $$ >perf-rt-v12/server.pid
cd partial
# Full model, long AV prompts: avoid the fault in launch_fattn<256,4,8>.
# Keep CUDA graphs and the v5 GDN, FC and CPU/GPU scheduling paths.
exec ../perf-pipeline/llama-omni-server -m "$dir/$model" -fa off -ngl 41 -ncmoe "$cpu" --no-op-offload -c "$ctx" -b 1024 -ub 512 -t 10 --host 127.0.0.1 --port 19095
