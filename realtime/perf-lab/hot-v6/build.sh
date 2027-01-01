#!/bin/bash
# Local opt-in build from the already installed v5 sources and compile_commands.json.
set -euo pipefail
cd "$(dirname "$0")"
out="$HOME/minicpm55/perf-hot-v6"
mkdir -p "$out"
exec 9>"$HOME/minicpm55/pruned-lt05/runtime.lock"
flock -n 9 || { echo "Active model, skipping rebuild" >&2;exit 1; }
python3 -B plans.py
python3 -B cpu/build.py
bash gpu/build.sh
bash runtime/link.sh
python3 -B runtime/scheduler.py
python3 -B runtime/head.py
bash check/run.sh build
cp base.sh base_stop.sh trial.sh series.sh "$out/"
cp stop_trial.sh "$out"/stop.sh
