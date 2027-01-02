#!/bin/bash
# Offline rebuild of the local, opt-in v7 overlay. Requires the existing v6 build.
set -euo pipefail
cd "$(dirname "$0")"
top=$HOME/minicpm55
out=$top/perf-hot-v7
test -s "$top/perf-hot-v6/libomni.so"
test -s "$top/perf-hot-v6/two.tsv"
test -s "$top/build/compile_commands.json"
mkdir -p "$out" "$top/pruned-lt05"
exec 9>"$top/pruned-lt05/runtime.lock"
flock -n 9 || { echo 'Realtime backend active. Stop it before rebuilding.' >&2;exit 1; }
unset PREPARE_ONLY
python3 -B cpu/build.py
python3 -B cpu-alt/build.py --base v7
python3 -B cpu/packed/build.py --with-q6
bash gpu/build.sh
bash runtime/link.sh
python3 -B runtime/scheduler.py
cp series.sh base.sh base_stop.sh trial.sh "$out/"
cp stop_trial.sh "$out/stop.sh"
