#!/bin/bash
# Reproduce a 1 Hz five-session trial. WSL Ubuntu + existing Windows gateway.
set -euo pipefail
cd "$(dirname "$0")"
source ./ready.sh
tag=${1:?new lowercase tag}
mode=${2:?base, trial or disk}
[[ "$tag" =~ ^[a-z0-9]+$ ]] || exit 2
top=$HOME/minicpm55
out=$top/perf-handoff-v9
py="${WIN_PYTHON:-python.exe}"
case "$mode" in
    base) stop=$out/base_stop.sh;;
    trial) stop=$out/stop.sh;;
    disk) stop=$PWD/stop.sh;;
    *) exit 2;;
esac
test -x "$py";test -f "$stop"
exec 8>"$top/perf-imma/gpu-bench.lock"
flock -n 8 || exit 1
test -z "$(ss -Hlnt '( sport = :19095 )')"
test ! -e "$out/$tag.log"
mkdir -p results
if compgen -G "results/${tag}_*" >/dev/null;then echo "Tag in use";exit 2;fi
gateway_idle() {
    "$py" -B -c 'import psutil;assert not any(c.laddr and c.laddr.port==8066 and c.status==psutil.CONN_ESTABLISHED for c in psutil.net_connections("tcp")), "gateway in use"'
}
gateway_idle
export H6_LAYOUT=two H6_MIN=2 H6_LIMIT=8 H6_BALANCED=0 H6_TRACE=1
export H9_SWITCH="$out/$tag.selector" OMNI_WIRE_TRACE=1 H8_COUNT=1 H9_TRACE=1
if [[ "$4" == *[8D]* ]];then
    export H9_RANK_SWITCH="$out/$tag.ranks"
    echo 0 >"$H9_RANK_SWITCH"
fi
echo 0 >"$H9_SWITCH"
bash "$out/series.sh" "$tag" "$mode" &
parent=$!
sleep 10
kill -0 "$parent"
pid=$(cat "$out/server.pid")
# Validate ownership even if another local profile has bound the test port.
[[ "$(ps -o ppid= -p "$pid"|tr -d ' ')" == "$parent" ]]
stop_ours() {
    if kill -0 "$parent" 2>/dev/null && [[ "$(cat "$out/server.pid")" == "$pid" ]]; then
        gateway_idle && bash "$stop" || { echo "Backend busy or ownership changed. Left running." >&2; return 1; }
        wait "$parent"
    fi
}
trap 'stop_ours' EXIT
# Use a fresh context per session but keep the same weights on the same device.
item=$3
order=$4
[[ "$item" == text || "$item" == short || "$item" == desk ]] || exit 2
[[ "$order" =~ ^[0-78D]+$ ]] || exit 2
printf 'i,mode,start,end\n' >"results/$tag.index"
for ((i=0;i<=${#order};i++));do
    bits=0
    if ((i)); then bits=${order:i-1:1};fi
    gateway_idle
    gpu_ready
    target=results/${tag}_${item}$i.json
    bits=$((16#$bits))
    if [[ -n "${H9_RANK_SWITCH:-}" ]];then
        echo $((bits/8)) >"$H9_RANK_SWITCH.tmp";mv "$H9_RANK_SWITCH.tmp" "$H9_RANK_SWITCH"
    fi
    echo $((bits%8)) >"$H9_SWITCH.tmp";mv "$H9_SWITCH.tmp" "$H9_SWITCH"
    start=$(wc -l <"$out/$tag.log")
    "$py" -B ../live26/replay.py "$item" --run --pipeline >"$target.tmp"
    end=$(wc -l <"$out/$tag.log")
    mv "$target.tmp" "$target"
    echo "$i,$bits,$start,$end" >>"results/$tag.index"
    echo "session=$i mode=$bits"
    python3 -B cross.py "$tag" "$item" current
done
trap - EXIT
stop_ours
python3 -B collect.py "$tag" 29
python3 -B cross.py "$tag" "$item"
