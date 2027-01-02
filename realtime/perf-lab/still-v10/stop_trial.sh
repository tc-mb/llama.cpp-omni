#!/usr/bin/env bash
# Stop just this profile, and only when the local service reports idle.
set -euo pipefail
cd "$HOME/minicpm55"
exec python3 - <<'PY'
import json, os, signal, subprocess, time, urllib.request
from pathlib import Path
pid = int(Path('perf-still-v10/server.pid').read_text())
p = Path('/proc')/str(pid)
if pid < 2 or not p.is_dir():
    raise SystemExit('No running backend matching server.pid')
if (p/'exe').resolve() not in {Path('build/bin/llama-omni-server').resolve(),
                              Path('perf-pipeline/llama-omni-server').resolve()}:
    raise SystemExit('Not the deployed executable')
args = (p/'cmdline').read_bytes().decode().strip('\0').split('\0')
env = (p/'environ').read_bytes().split(b'\0')
if (b'OMNI_FULL_STILL_V10=1' not in env or not any(v.startswith(b'H6_PLAN=') for v in env) or args[args.index('--port')+1]!='19095' or args[args.index('--host')+1]!='127.0.0.1'
    or Path(args[args.index('-m')+1]) != Path('/dev/shm/minicpm-fa6/MiniCPM-o-5_5-Q4_K_M.gguf').absolute()
    or b'OMNI_FULL_V5=1' not in env):
    raise SystemExit('Not the temporary v10 profile on 19095')
with urllib.request.urlopen('http://127.0.0.1:19095/live',timeout=4) as f:
    status=json.load(f)
if status.get('status')!='ok' or status.get('sessions')!=0 or status.get('stalled')!=0:
    raise SystemExit('Backend in use or unavailable. Left running.')
if subprocess.check_output(['ss','-Hnt','state','established','( sport = :19095 )']).strip():
    raise SystemExit('A client is connected, possibly initializing. Left running.')
os.kill(pid,signal.SIGINT)
for _ in range(100):
    if not p.exists():
        print('Stopped realtime backend',pid)
        break
    time.sleep(.1)
else:
    raise SystemExit('Still stopping. No forced termination.')
PY
