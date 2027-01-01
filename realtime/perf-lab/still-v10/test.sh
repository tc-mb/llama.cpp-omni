#!/bin/bash
# Reproduce a 1 Hz multi-session trial. WSL Ubuntu + existing Windows gateway.
set -euo pipefail
cd "$(dirname "$0")"
source ./ready.sh
tag=${1:?new lowercase tag}
mode=trial; shift
if [[ "$tag" =~ ^[a-z0-9]+$ && -f "$tag.extra" ]];then mapfile -t extra <"$tag.extra";set -- "$@" "${extra[@]}";fi
[[ "$tag" =~ ^[a-z0-9]+$ ]] || exit 2
top=$HOME/minicpm55
out=$top/perf-still-v10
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
export OMNI_STILL_TEST_FILE="$out/$tag.mode"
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
printf 'case,mode,start,end\n' >"results/$tag.index"
for spec in "$@";do
    test_case=${spec%.*}
    policy=${spec#*.}
    [[ "$test_case" =~ ^[a-z]+$ && "$policy" =~ ^(off|skip|cache|guard)$ ]] || exit 2
    target=results/${tag}_$spec.json
    test ! -e "$target"
    gateway_idle
    gpu_ready
    echo "$policy" >"$OMNI_STILL_TEST_FILE.tmp"
    mv "$OMNI_STILL_TEST_FILE.tmp" "$OMNI_STILL_TEST_FILE"
    start=$(wc -l <"$out/$tag.log")
    echo "$(date -u) $spec"
    "$py" -B client.py "$test_case" --run --pipeline >"$target.tmp"
    end=$(wc -l <"$out/$tag.log")
    mv "$target.tmp" "$target"
    echo "$test_case,$policy,$start,$end" >>"results/$tag.index"
    python3 -B -c 'import json,sys,statistics as s;d=json.load(open(sys.argv[1]));print(d["commits"],s.median(d["commit_latency_ms"]),d["kv"][-1],d["output_digest"][:9],[(v["unit"],str(v["call"])[:88]) for v in d["calls"]])' "$target"
done
trap - EXIT
stop_ours
grep -E '\[prof\] (encoder|llm prefill|llm decode)|\[still\]|CUDA error' "$out/$tag.log" >"results/$tag.log"
cp "$out/$tag.csv" results/
