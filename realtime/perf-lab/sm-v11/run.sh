#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
r=$HOME/minicpm55
x=$r/perf-sm-v11
exec 8>"$r/perf-imma/gpu-bench.lock"
flock -n 8
export LD_LIBRARY_PATH="$r/perf-hot-v7/cpu/packed6:$r/perf-glue/fusion:$r/build/bin:/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib"
export OMNI_V7_CPU=13 H7_Q6=1 GGML_CPU_MINICPM_VNNI=1
gpu_ready(){
    curl -fsS --max-time 4 http://127.0.0.1:19095/live | python3 -c 'import json,sys;d=json.load(sys.stdin);assert d["status"]=="ok" and d["sessions"]==d["stalled"]==0'
    test -z "$(ss -Hnt state established '( sport = :19095 )')"
    "${WIN_PYTHON:-python.exe}" -B -c 'import psutil;assert not any(c.laddr and c.laddr.port==8066 and c.status==psutil.CONN_ESTABLISHED for c in psutil.net_connections("tcp"))'
    read f u < <(nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits|tr -d ,)
    echo "free=$f util=$u"
    (( f>10500 ))
    if (( u>=45 ));then
        if (( ${1:-0}>=4 ));then return 1;fi
        sleep 2
        gpu_ready "$((${1:-0}+1))"
    fi
}
# WSL's utilization counter can include the preceding process. Retry only
# that reading. Abort on any session or live/VRAM check failure.
if [[ ${1:-} == gdn ]]; then
    gpu_ready
    bash gdn/check.sh run
    exit
fi
outdir=${SM11_OUT:-results}
mkdir -p "$outdir"
mode=run
if [[ ${1:-} == mixed ]]; then
    shift
    mode=mixed
    export H6_MIN=2 H6_TRACE=0 H7_PACK=0 H6_PLAN="$x/mixed.tsv" H6_LIMIT=0 H11_PAIR=1
fi
for rep in "$@";do
    [[ "$rep" =~ ^[0-9]+$ ]]
    dest="$outdir/$mode$rep.csv"
    test ! -e "$dest"
    gpu_ready
    if [[ $mode == mixed ]];then
        "$x/mixed" /dev/shm/minicpm-fa6/MiniCPM-o-5_5-Q4_K_M.gguf "$r/perf-hot-v7/libhot_v6.so" "$x/libhot_v6.so" "$rep" >"$dest.tmp"
    else
        "$x/bench" /dev/shm/minicpm-fa6/MiniCPM-o-5_5-Q4_K_M.gguf "$r/perf-hot-v7/libhot_v6.so" "$rep" >"$dest.tmp"
    fi
    mv "$dest.tmp" "$dest"
    awk -F, '$4==84' "$dest"
done
