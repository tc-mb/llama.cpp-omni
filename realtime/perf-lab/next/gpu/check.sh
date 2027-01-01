#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/minicpm55"
export LD_LIBRARY_PATH="$PWD/perf-gpu5:$PWD/build/bin:/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib"
python3 - <<'PY'
import json,sys,urllib.request,urllib.error
try:
    with urllib.request.urlopen('http://127.0.0.1:19095/live',timeout=2) as r:
        d=json.load(r)
    print(d,file=sys.stderr)
    if d.get('sessions')!=0 or d.get('status')!='ok':
        raise SystemExit('Backend busy')
except urllib.error.URLError as e:
    if not isinstance(e.reason,ConnectionRefusedError):raise
    print('19095 not listening',file=sys.stderr)
PY
nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | python3 -c 'import sys; free,util=map(int,sys.stdin.readline().split(",")); print(f"free={free} MiB gpu={util}%",file=sys.stderr); assert free>=700 and util<20'
exec perf-gpu5/check
