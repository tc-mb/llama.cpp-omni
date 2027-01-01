#!/bin/bash
# Validate an already-running D-drive cache profile. No service ownership changes.
set -euo pipefail
cd "$(dirname "$0")"
source ./ready.sh
out=$HOME/minicpm55/perf-still-v10
tag=${1:-disk}
[[ "$tag" =~ ^[a-z0-9]+$ && ! -e "results/$tag.json" ]]
exec 8>"$HOME/minicpm55/perf-imma/gpu-bench.lock"
flock -n 8
pid=$(cat "$out/server.pid")
grep -Fq "$out/libomni.so" /proc/"$pid"/maps
tr '\0' '\n' </proc/"$pid"/environ |grep -E '^OMNI_STILL_VIDEO=cache$'
tr '\0' '\n' </proc/"$pid"/cmdline |grep -F "$HOME/minicpm55/cua-run/weights/MiniCPM-o-5_5-Q4_K_M.gguf"
gpu_ready
"${WIN_PYTHON:-python.exe}" -B client.py short --run --pipeline > "results/$tag.json.tmp"
mv "results/$tag.json.tmp" "results/$tag.json"
python3 -B - "$tag" <<'PY'
import json,sys
d=json.load(open('results/'+sys.argv[1]+'.json'))
ref=json.load(open('results/av1_short.off.json'))
for k in ['config','commits','order','kv','output','output_digest','unfinished']:assert d[k]==ref[k],k
assert all(r.get('n_tts_tokens')==0 for r in d['unit_metrics'])
print('smoke OK',d['init_s'],d['commit_latency_ms'],d['calls'])
PY
