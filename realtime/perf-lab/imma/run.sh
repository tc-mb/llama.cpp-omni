#!/usr/bin/env bash
# Private microbench only. Do not add this overlay to a production server.
set -euo pipefail
cd "$HOME/minicpm55"
case "${1:-}" in check|dense) ;; *) echo 'Use check or dense'; exit 2 ;; esac
exec 9>perf-imma/gpu-bench.lock
flock -n 9
if ss -Hlt '( sport = :19095 )' | grep -q .; then
    curl -fsS --max-time 3 http://127.0.0.1:19095/live | python3 -c 'import sys,json; s=json.load(sys.stdin); assert s["status"]=="ok" and s["sessions"]==s["stalled"]==0'
    test -z "$(ss -Hnt state established '( sport = :19095 )')"
fi
read -r mem util < <(nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ',')
echo "GPU free=$mem MiB utilization=$util%" >&2
test "$mem" -gt 1450 && test "$util" -lt 50 || exit 3
export LD_LIBRARY_PATH="$PWD/perf-imma:$PWD/build/bin:/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib"
exec timeout 60s "perf-imma/$1" pruned-lt05/weights/*7038.gguf
