#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
r=$HOME/minicpm55
exec 8>"$r/perf-imma/gpu-bench.lock"
flock -n 8
test -z "$(ss -Hlnt '( sport = :19095 )')"
mkdir -p "$r/perf-handoff-v9/cpu"
python3 -B build.py >"$r/perf-handoff-v9/cpu/build.log" 2>&1
bash bench.sh build
for rep in 1 2 3;do
    for j in 0 1 2;do
        c=$(( (rep+j-1)%3+1 ))
        export CAND=$c
        unset COLD FLIP
        if [[ $rep == 1 || $rep == 2 ]];then export COLD=1;fi
        if [[ $rep == 2 ]];then export FLIP=1;fi
        name="rank${c}_rep${rep}.csv"
        test ! -e "$name"
        bash bench.sh >"$name.tmp"
        mv "$name.tmp" "$name"
        awk -F, '$4==1 && $5==0 && $6==0{print $1,$7,$8,$9}' "$name"
    done
done
