#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$HOME/minicpm55"
out="$PWD/perf-nsys/v4-live"
mkdir -p "$out"
rt=/mnt/d/llama-omni-models/pruned-lt05/run_realtime.sh
trace=/mnt/d/llama-omni-models/perf-lab/nsight/trace.sh
[[ $1 =~ ^[a-zA-Z0-9]+$ && ! -e "$out/$1.log" ]]
if [[ "$2" == nsys ]]; then
    export OMNI_NSYS_GRAPH=node:host-only OMNI_NSYS_SESSION=duplex26v4
    exec bash "$trace" launch bash "$rt" > "$out/$1.log" 2>&1
elif [[ "$2" == normal ]]; then
    exec bash "$rt" > >(LC_ALL=C grep --line-buffered -E "\[prof\] (llm prefill|llm decode|encoder index=)" > "$out/$1.log") 2>&1
else
    exit 1
fi
