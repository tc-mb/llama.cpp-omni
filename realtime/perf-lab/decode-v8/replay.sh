#!/bin/bash
# Reproduce a 1 Hz five-session trial. WSL Ubuntu + existing Windows gateway.
set -euo pipefail
cd "$(dirname "$0")"
tag=${1:?new lowercase tag}
mode=${2:?base, trial or disk}
[[ "$tag" =~ ^[a-z0-9]+$ ]] || exit 2
top=$HOME/minicpm55
out=$top/perf-decode-v8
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
for item in desk green long short text;do
    read f u < <(nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits|tr -d ,)
    (( f>480 && u<65 ))
    target=results/${tag}_$item.json
    echo "$(date -u) $item"
    if [[ $item == long ]];then
        "$py" -B ../stream/check.py --run --expect-pipeline --desktop --cycle --silent 3 --repeat 7 --seconds 30 --no-reply >"$target.tmp"
    else
        "$py" -B ../live26/replay.py "$item" --run --pipeline >"$target.tmp"
    fi
    mv "$target.tmp" "$target"
    python3 -B -c 'import json,sys,statistics as s; d=json.load(open(sys.argv[1])); print(d["commits"],s.median(d["commit_latency_ms"]),d["output_digest"][:10])' "$target"
done
trap - EXIT
stop_ours
python3 -B collect.py "$tag" 29
