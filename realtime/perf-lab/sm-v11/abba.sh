#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
x=$HOME/minicpm55/perf-sm-v11
i=0
for mode in base both both base;do
    i=$((i+1))
    echo "$i $mode"
    SM11_TIME=$i bash probe.sh "$mode" >"$x/run-$i.log" || { tail -6 "$x/run-$i.log";exit 1; }
    file="$x/timed-$i-$mode"
    test "$(wc -l <"$file.csv")" = 176
    tail -1 "$x/run-$i.log"
    cmp "$x/timed-1-base.bin" "$file.bin"
done
