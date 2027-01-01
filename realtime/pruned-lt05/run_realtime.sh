#!/usr/bin/env bash
# Local 9900X / RTX 4060 Ti profile. Use run_pruned.sh directly for stock.
set -euo pipefail
rt=$(cd "$(dirname "$0")" && pwd)
export PRUNED_PORT=${PRUNED_PORT:-19095}
# All trunk layers on GPU. Keep the first 19 routed FFNs on CPU in v1/v2.
export PRUNED_NGL=41 PRUNED_CPU_MOE=19 PRUNED_LOCAL_OPS=1
export PRUNED_THREADS=10 PRUNED_UB=512 PRUNED_POOL=1
export GGML_CPU_MINICPM_VNNI=1 PRUNED_MMQ=16 PRUNED_FC=1
export PRUNED_HOST_MOE=0 PRUNED_DIRECT=0
# v1 restores the original pool + MMQ16 + FC boundary-only profile.
export PRUNED_RT_VERSION=${PRUNED_RT_VERSION:-4}
export PRUNED_STREAM=0 PRUNED_DUPLEX=0
case "$PRUNED_RT_VERSION" in
    1)
        export PRUNED_CUDA="" PRUNED_GLUE=0 OMNI_FC_DEFER_IDLE=0 OMNI_AV_PIPELINE=0 ;;
    2|3|4|5)
        export PRUNED_CUDA=cutlass CPM_CUDA_GRAPHS=64
        if [[ $PRUNED_RT_VERSION != 2 ]]; then
            export PRUNED_STREAM=1 PRUNED_CPU_MOE=16 CPM_CUDA_GRAPHS=128
            if [[ $PRUNED_RT_VERSION != 3 ]]; then export PRUNED_DUPLEX=1; fi
            if [[ $PRUNED_RT_VERSION == 5 ]]; then
                export OMNI_GDN5="${OMNI_GDN5:-1}" OMNI_BOUNDARY_HEAD="${OMNI_BOUNDARY_HEAD:-1}"
            fi
            export OMNI_AV_PIPELINE="${OMNI_AV_PIPELINE:-1}"
            export OMNI_DENSE4="${OMNI_DENSE4:-2}"
            export OMNI_WIRE_VERIFY="${OMNI_WIRE_VERIFY:-1}"
        fi
        export GGML_CUDA_MINICPM_CUTLASS="${GGML_CUDA_MINICPM_CUTLASS:-109}"
        export GGML_CUDA_MINICPM_TOPK=1 PRUNED_GLUE=1
        export GGML_MINICPM_ASYNC=1 GGML_MINICPM_REDUCE=1 GGML_MINICPM_FUSE=1
        export OMNI_FC_DEFER_IDLE="${OMNI_FC_DEFER_IDLE:-1}"
        export OMNI_AV_PIPELINE="${OMNI_AV_PIPELINE:-0}"
        for lib in perf-cutlass/libggml-cuda.so.0 perf-glue/fusion/libggml-base.so.0; do
            if [[ ! -s "$HOME/minicpm55/$lib" ]]; then
                echo "Missing $lib. Run bash $rt/../perf-lab/build-v2.sh or use PRUNED_RT_VERSION=1." >&2
                exit 2
            fi
        done
        ;;
    *) echo 'Use PRUNED_RT_VERSION=1, 2, 3, 4 or 5' >&2; exit 1 ;;
esac
for lib in perf-pool/libggml-cpu.so.0 perf-kernels/libggml-cuda.so.0 perf-fc/libomni.so; do
    if [[ ! -s "$HOME/minicpm55/$lib" ]]; then
        echo "Missing $lib. Run bash $rt/../perf-lab/build.sh first." >&2
        exit 2
    fi
done
exec bash "$rt/run_pruned.sh"
