#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out=$HOME/minicpm55/perf-handoff-v9
mkdir -p "$out"
test -z "$(ss -Hlnt '( sport = :19095 )')"
bash mapped/build.sh
python3 -B runtime/gpu.py
python3 -B runtime/scheduler.py
python3 -B cpu/build.py
for f in base.sh base_stop.sh trial.sh stop_trial.sh series.sh start.sh stop.sh replay.sh;do bash -n "$f";done
cp base.sh base_stop.sh trial.sh series.sh "$out/"
cp stop_trial.sh "$out/stop.sh"
nm -D --defined-only "$out/gpu/libggml-cuda.so.0" | grep -E ' h9_(stream|plan)$'
