#!/usr/bin/env bash
# Run from WSL. "launch" stays in the foreground while the application runs.
# Use "begin NAME" and "end" in another shell for each window of interest.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root="${HOME}/minicpm55"
out="$root/perf-nsys"
mkdir -p "$out"
nsys=${NSYS_BIN:-/usr/local/cuda/bin/nsys}
session=${OMNI_NSYS_SESSION:-prunedOmni}
name=${2:-}
case "${1:-}" in
  build)
    g++ -std=c++17 -O2 -shared -fPIC -I"$root/partial/include" -I"$root/partial/ggml/include" \
      -I/usr/local/cuda-12.8/include "$here/marks.cpp" -o "$out/marks-$$.so" -ldl
    mv "$out/marks-$$.so" "$out/marks.so"
    ;;
  launch)
    shift
    (( $# > 0 )) || { echo "launch requires a command" >&2; exit 1; }
    test -s "$out/marks.so" || bash "$here/trace.sh" build
    probes="$out/marks.so"
    if [[ ${OMNI_NSYS_CPU:-0} == 1 ]]; then
      if [[ ${PRUNED_POOL:-0} != 0 || ${PRUNED_HOST_MOE:-0} != 0 ]]; then
        echo 'CPU operator probe is specific to the stock OpenMP/backend libraries.' >&2
        exit 2
      fi
      test -s "$out/cpu-probe.so" || python3 "$here/build_cpu_probe.py"
      probes="$probes:$out/cpu-probe.so"
    fi
    exec "$nsys" launch --session-new="$session" --trace=cuda,nvtx \
      --cuda-graph-trace="${OMNI_NSYS_GRAPH:-graph:host-only}" \
      bash -c 'export LD_PRELOAD="$1${LD_PRELOAD:+:$LD_PRELOAD}"; shift; exec "$@"' bash "$probes" "$@"
    ;;
  begin)
    [[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "begin needs a simple capture name" >&2; exit 1; }
    exec "$nsys" start --session="$session" --sample=none --cpuctxsw=none --export=sqlite \
      -o "$out/$name"
    ;;
  end)
    exec "$nsys" stop --session="$session"
    ;;
  list)
    exec "$nsys" sessions list
    ;;
  report)
    [[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 1
    exec python3 "$here/analyze.py" "$out/$name.sqlite"
    ;;
  *)
    echo "Usage: bash $0 build | launch CMD ... | begin NAME | end | list | report NAME" >&2
    exit 2
    ;;
esac
