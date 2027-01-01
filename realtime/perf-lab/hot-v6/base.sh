#!/usr/bin/env bash
# Local v5 profile for the original Q4_K_M GGUF, without route tracing or speech synthesis.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=/mnt/d/llama-omni-models
cd "$HOME/minicpm55"
model=MiniCPM-o-5_5-Q4_K_M.gguf
dir=/dev/shm/minicpm-fa6
full=$repo/MiniCPM-o-5_5-gguf
test -s perf-fa6/verified && test -O "$dir/$model" && test "$(stat -c %s "$dir/$model")" = "$(stat -c %s "$full/$model")" || exit 2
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
mkdir -p perf-full-v5 pruned-lt05
exec 8>instance.lock
flock -n 8 || { echo 'Stock backend is running' >&2; exit 1; }
exec 9>pruned-lt05/runtime.lock
flock -n 9 || { echo 'Realtime backend is running' >&2; exit 1; }
if [[ -n $(ss -Hlnt '( sport = :19095 )') ]]; then echo '19095 is in use' >&2; exit 1; fi
export LD_LIBRARY_PATH="$PWD/perf-head5:$PWD/perf-gdn5:$PWD/perf-glue/fusion:$PWD/perf-pool:$PWD/build/bin:/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib"
export OMNI_FULL_V5=1 OMP_NUM_THREADS=8 CPM_CUDA_GRAPHS=128
export GGML_CPU_MINICPM_VNNI=1 GGML_CUDA_MINICPM_MMQ=16 GGML_CUDA_MINICPM_CUTLASS=109 GGML_CUDA_MINICPM_TOPK=1
export GGML_MINICPM_ASYNC=1 GGML_MINICPM_FUSE=1 GGML_MINICPM_REDUCE=1
export OMNI_AV_PIPELINE=1 OMNI_BOUNDARY_HEAD=1 OMNI_DENSE4=2 OMNI_FC_BATCH_CLOSE=1
export OMNI_FC_DEFER_IDLE=1 OMNI_GDN5=1 OMNI_WIRE_VERIFY=1
unset OMNI_BENCH_CSV
echo $$ >perf-hot-v6/server.pid
cd partial
# Full model, long AV prompts: avoid the fault in launch_fattn<256,4,8>.
# Keep CUDA graphs and the v5 GDN, FC and CPU/GPU scheduling paths.
exec ../perf-pipeline/llama-omni-server -m "$dir/$model" -fa off -ngl 41 -ncmoe 27 --no-op-offload -c "$ctx" -b 1024 -ub 512 -t 10 --host 127.0.0.1 --port 19095
