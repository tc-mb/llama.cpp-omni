#!/usr/bin/env bash
# Optional full-model v9 handoff experiment. Keep v7 and v8 independent.
set -euo pipefail
# Opt in only by running this v9 entry point. See README for limitations.
export H9_MODE=${H9_MODE:-5}
[[ "$H9_MODE" =~ ^(0|5)$ ]] || exit 2
unset H9_SWITCH H9_RANK_SWITCH H9_VERIFY H9_TRACE
export H9_RANK=0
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
for lib in perf-handoff-v9/{libggml-base.so.0,gpu/libggml-cuda.so.0,mapped/libh9_mapped.so};do test -s "$lib";done
export LD_LIBRARY_PATH="$PWD/perf-handoff-v9:$PWD/perf-handoff-v9/gpu:$PWD/perf-handoff-v9/mapped:$PWD/perf-decode-v8:$PWD/perf-decode-v8/cpu:$PWD/perf-hot-v7:$PWD/perf-hot-v7/cpu/packed6:$PWD/perf-hot-v6:$PWD/perf-hot-v6/cpu:$PWD/perf-head5:$PWD/perf-gdn5:$PWD/perf-glue/fusion:$PWD/perf-pool:$PWD/build/bin:/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib"
if [[ -n "${H9_RANK_SWITCH:-}" || "${H9_RANK:-0}" != 0 ]];then
    test -s "$PWD/perf-handoff-v9/cpu/libggml-cpu.so.0"
    export LD_LIBRARY_PATH="$PWD/perf-handoff-v9/cpu:$LD_LIBRARY_PATH"
fi
export OMNI_FULL_V5=1 OMP_NUM_THREADS=8 CPM_CUDA_GRAPHS=128
export GGML_CPU_MINICPM_VNNI=1 GGML_CUDA_MINICPM_MMQ=16 GGML_CUDA_MINICPM_CUTLASS=109 GGML_CUDA_MINICPM_TOPK=1
export GGML_MINICPM_ASYNC=1 GGML_MINICPM_FUSE=1 GGML_MINICPM_REDUCE=1
export OMNI_AV_PIPELINE=1 OMNI_BOUNDARY_HEAD=1 OMNI_DENSE4=2 OMNI_FC_BATCH_CLOSE=1
export OMNI_FC_DEFER_IDLE=1 OMNI_GDN5=1 OMNI_WIRE_VERIFY=1
unset OMNI_BENCH_CSV H7_SWEEP H7_PROFILE OMNI_RT8_TRIAL OMNI_RT8_TEST_PATH
export H6_MIN=${H6_MIN:-2} H6_LIMIT=${H6_LIMIT:-8} H6_BALANCED=${H6_BALANCED:-0}
export H7_PACK=${H7_PACK:-0} OMNI_V7_CPU=${OMNI_V7_CPU:-13} H7_Q6=${H7_Q6:-1}
[[ "$H7_PACK" =~ ^[01]$ && "$H7_Q6" =~ ^[01]$ && "$OMNI_V7_CPU" =~ ^(0|1|5|13)$ ]] || exit 2
for lib in perf-hot-v7/{libggml-base.so.0,libhot_v6.so,cpu/packed6/libggml-cpu.so.0}; do test -s "$lib";done
export OMNI_FULL_V9=1 H8_CPU=${H8_CPU:-1} OMNI_RT8_FLAGS=${OMNI_RT8_FLAGS:-3}
[[ "$H8_CPU" =~ ^[01]$ && "$OMNI_RT8_FLAGS" =~ ^[0123]$ ]] || exit 2
for lib in perf-decode-v8/{libomni.so,cpu/libggml-cpu.so.0};do test -s "$lib";done
case "${H6_LAYOUT:-two}" in
    two|mid) cpu=29;;
    one|narrow|four) cpu=28;;
    three) cpu=30;;
    five) cpu=32;;
    seven) cpu=34;;
    tiny) cpu=27;;
    *) exit 2;;
esac
export H6_PLAN="$PWD/perf-hot-v6/${H6_LAYOUT:-two}.tsv"
for lib in "$H6_PLAN" perf-hot-v6/{libomni.so,libggml-base.so.0,libhot_v6.so,cpu/libggml-cpu.so.0};do test -s "$lib";done
echo $$ >perf-handoff-v9/server.pid
cd partial
# Full model, long AV prompts: avoid the fault in launch_fattn<256,4,8>.
# Keep CUDA graphs and the v5 GDN, FC and CPU/GPU scheduling paths.
exec ../perf-pipeline/llama-omni-server -m "$dir/$model" -fa off -ngl 41 -ncmoe "$cpu" --no-op-offload -c "$ctx" -b 1024 -ub 512 -t 10 --host 127.0.0.1 --port 19095
