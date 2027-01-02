#!/usr/bin/env bash
# Local Ubuntu / llama-omni installation. Always launch in a separate process.
set -euo pipefail
rt=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/minicpm55"
export LD_LIBRARY_PATH="$rt:$PWD/build/bin:/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib"
if [[ ${PRUNED_POOL:-0} == 1 ]]; then
    test -s "$PWD/perf-pool/libggml-cpu.so.0"
    export LD_LIBRARY_PATH="$PWD/perf-pool:$LD_LIBRARY_PATH"
fi
if [[ ${PRUNED_HOST_MOE:-0} == 1 ]]; then
    test -s "$PWD/perf-kernels/sched/libggml-base.so.0"
    export LD_LIBRARY_PATH="$PWD/perf-kernels/sched:$LD_LIBRARY_PATH"
    export GGML_MINICPM_HOST_MOE=1
fi
if [[ ${PRUNED_FC:-0} == 1 ]]; then
    test -s "$PWD/perf-fc/libomni.so"
    export LD_LIBRARY_PATH="$PWD/perf-fc:$LD_LIBRARY_PATH"
    export OMNI_FC_BATCH_CLOSE=1
    if [[ ${OMNI_FC_DEFER_IDLE:-0} == 1 ]]; then
        test -s "$PWD/perf-defer/libomni.so"
        export LD_LIBRARY_PATH="$PWD/perf-defer:$LD_LIBRARY_PATH"
    fi
fi
if [[ ${PRUNED_MMQ:-0} != 0 ]]; then
    [[ $PRUNED_MMQ =~ ^(8|16|32)$ ]]
    test -s "$PWD/perf-kernels/libggml-cuda.so.0"
    export LD_LIBRARY_PATH="$PWD/perf-kernels:$LD_LIBRARY_PATH"
    export GGML_CUDA_MINICPM_MMQ="$PRUNED_MMQ"
fi
for overlay in graph cutlass glue; do
    case "$overlay" in
        graph) [[ ${PRUNED_CUDA:-} == graph ]] || continue; so=libggml-cuda.so.0 ;;
        cutlass) [[ ${PRUNED_CUDA:-} == cutlass ]] || continue; so=libggml-cuda.so.0 ;;
        glue)
            [[ ${PRUNED_GLUE:-0} == 1 ]] || continue
            so=libggml-base.so.0
            if [[ ${GGML_MINICPM_FUSE:-0} == 1 ]]; then overlay=glue/fusion; fi ;;
    esac
    test -s "$PWD/perf-$overlay/$so"
    export LD_LIBRARY_PATH="$PWD/perf-$overlay:$LD_LIBRARY_PATH"
done
if [[ ${PRUNED_STREAM:-0} == 1 ]]; then
    for lib in libomni.so libggml-cuda.so.0; do
        if [[ ! -s "$PWD/perf-stream/$lib" ]]; then
            echo "Missing perf-stream/$lib. Run bash $rt/../perf-lab/stream/build.sh or use PRUNED_RT_VERSION=2." >&2
            exit 2
        fi
    done
    export LD_LIBRARY_PATH="$PWD/perf-stream:$LD_LIBRARY_PATH"
    if [[ ${PRUNED_DUPLEX:-0} == 1 ]]; then
        if [[ ! -s "$PWD/perf-duplex/libomni.so" ]]; then
            echo "Missing perf-duplex/libomni.so. Run python3 $rt/../perf-lab/duplex/build.py or use PRUNED_RT_VERSION=3." >&2
            exit 2
        fi
        export LD_LIBRARY_PATH="$PWD/perf-duplex:$LD_LIBRARY_PATH"
        if [[ ${PRUNED_RT_VERSION:-} == 5 ]]; then
            for lib in perf-head5/libomni.so perf-gdn5/libggml-cuda.so.0; do
                if [[ ! -s "$PWD/$lib" ]]; then
                    echo "Missing $lib. See $rt/../perf-lab/next/README.md or use PRUNED_RT_VERSION=4." >&2
                    exit 2
                fi
            done
            export LD_LIBRARY_PATH="$PWD/perf-head5:$PWD/perf-gdn5:$LD_LIBRARY_PATH"
        fi
    fi
fi
export OMP_NUM_THREADS=8
model=$(find "$rt" -maxdepth 1 -name '*-pruned-lt05-7038.gguf' -type f -print -quit)
test -s "$model"
test -s "$rt/libllama.so.0"
test -x build/bin/llama-omni-server
export PYTHONUNBUFFERED=1
ulimit -c 0
if [[ "${1:-}" == 'text' ]]; then
    shift
    exec "$rt/chat" "$model" "$@"
fi
if [[ "${1:-}" == 'probe' ]]; then
    shift
    exec "$PWD/les/trace_probe" "$model" "${1:-0}" 0 0
fi
rt2=$HOME/minicpm55/pruned-lt05
mkdir -p "$rt2/weights"
exec 9>"$rt2/runtime.lock"
flock -n 9 || { echo 'Pruned instance already running'; exit 2; }
if [[ -e "$rt2/weights/$(basename "$model")" ]]; then
    test "$(readlink -f "$rt2/weights/$(basename "$model")")" = "$model"
else
    ln -s "$model" "$rt2/weights/$(basename "$model")"
fi
for mod in audio vision; do
    test -d "$PWD/cua-run/weights/$mod"
    if [[ ! -e "$rt2/weights/$mod" ]]; then ln -s "$(readlink -f "$PWD/cua-run/weights/$mod")" "$rt2/weights/$mod";fi
done
test ! -d "$rt2/weights/tts"
test ! -d "$rt2/weights/token2wav-gguf"
weights="$rt2/weights"
if [[ ${OMNI_LAB_TRIAL:-} =~ ^[a-f0-9]{32}$ && ${PRUNED_TMPFS:-0} == 1 ]]; then
    scratch=/dev/shm/cpm55-v2/pruned-lt05/weights
    test -O "$scratch"
    test "$(stat -c %s "$scratch/$(basename "$model")")" == "$(stat -c %s "$model")"
    for mod in audio vision; do test "$scratch/$mod" -ef "$weights/$mod"; done
    test ! -e "$scratch/tts" && test ! -e "$scratch/token2wav-gguf" || exit 1
    weights=$scratch
fi
port=${PRUNED_PORT:-19096}
ctx=$(tr -d '\r' < "$rt/context.txt")
if [[ ! "$ctx" =~ ^[1-9][0-9]{0,5}$ ]] || (( ctx < 8192 || ctx > 131072 || ctx % 256 != 0 )); then
    echo "context.txt: enter a multiple of 256 between 8192 and 131072" >&2
    exit 1
fi
opts=()
if [[ -n ${PRUNED_CPU_MOE:-} ]]; then
    [[ $PRUNED_CPU_MOE =~ ^([0-9]|[1-3][0-9]|40)$ ]]
    opts+=(-ncmoe "$PRUNED_CPU_MOE")
fi
if [[ ${PRUNED_DIRECT:-0} == 1 ]]; then opts+=(--no-mmap); fi
if [[ ${PRUNED_LOCAL_OPS:-0} == 1 ]]; then opts+=(--no-op-offload); fi
echo "Pruned backend: port=$port context=$ctx ngl=${PRUNED_NGL:-8} fc=${PRUNED_FC:-0} mmq=${PRUNED_MMQ:-0} ${opts[*]}"
echo $$ > "$rt2/server.pid"
binary=../build/bin/llama-omni-server
if [[ ${OMNI_AV_PIPELINE:-0} == 1 ]]; then binary=../perf-pipeline/llama-omni-server; fi
cd partial
exec "$binary" -m "$weights/$(basename "$model")" -ngl "${PRUNED_NGL:-8}" -c "$ctx" -b 1024 -ub "${PRUNED_UB:-512}" -t "${PRUNED_THREADS:-10}" "${opts[@]}" --host 127.0.0.1 --port "$port"
