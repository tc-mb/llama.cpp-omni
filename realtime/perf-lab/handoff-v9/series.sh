#!/bin/bash
# Launch a verified test service with telemetry and exit after external idle stop.
set -euo pipefail
cd "$HOME/minicpm55"
tag=$1
mode=$2
[[ $tag =~ ^[a-z0-9]+$ ]] && [[ $mode == base || $mode == trial || $mode == disk ]] || exit 1
out="$PWD/perf-handoff-v9"
test ! -e "$out/$tag.log"
test ! -e "$out/$tag.csv"
read m u < <(nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits|tr -d ,)
echo "free=$m util=$u"
test "$m" -gt 11600; test "$u" -lt 65
test -z "$(ss -Hlnt '( sport = :19095 )')"
umask 077
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader,nounits -lms 200 >"$out/$tag.csv" &
prof=$!
trap 'kill -TERM "$prof" 2>/dev/null || true' EXIT
entry="$out/$mode.sh"
if [[ $mode == disk ]];then entry=/mnt/d/llama-omni-models/perf-lab/handoff-v9/start.sh;fi
bash "$entry" >"$out/$tag.log" 2>&1
