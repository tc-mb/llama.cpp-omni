#!/usr/bin/env bash
# Rebuild only this machine's private decoder. The v6/v7 layers stay untouched.
set -euo pipefail
cd "$(dirname "$0")"
root=$HOME/minicpm55
out=$root/perf-decode-v8
test -s "$root/perf-hot-v6/omni.cpp"
test -s "$root/perf-hot-v7/cpu/packed6/ggml-cpu.c"
test -s "$root/perf-hot-v7/libhot_v6.so"
mkdir -p "$out" "$root/pruned-lt05"
exec 9>"$root/pruned-lt05/runtime.lock"
flock -n 9 || { echo 'Active server. Stop it before rebuilding.' >&2;exit 1; }
python3 -B cpu/build.py
python3 -B runtime/head.py
if [[ "${1:-}" == --gpu ]];then python3 -B gpu/build.py;fi
cp base.sh base_stop.sh trial.sh series.sh "$out/"
cp stop_trial.sh "$out/stop.sh"
