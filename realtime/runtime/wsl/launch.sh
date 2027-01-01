#!/bin/bash
set -euo pipefail
cd ~/minicpm55
export PATH=/usr/local/cuda-12.8/bin:$PATH
export PYTHONUNBUFFERED=1
exec 9>instance.lock
flock -n 9 || { echo 'Already running'; exit 1; }
rm -f ready
echo $$ > supervisor.pid
trap 'rm -f "$HOME/minicpm55/supervisor.pid" "$HOME/minicpm55/ready"; if [[ -n "${engine:-}" ]]; then kill -TERM "$engine" 2>/dev/null || true; fi' EXIT
trap 'exit 0' TERM INT
cd partial
for layers in 12 8 5; do
  echo "Starting $(date -Is) with $layers GPU layers"
  OMNI_LAYERS=$layers bash ../server.sh > "../server-$layers.log" 2>&1 &
  engine=$!
  echo "Loading model. Log: $HOME/minicpm55/server-$layers.log"
  if python3 /mnt/d/llama-omni-models/runtime/client.py init "$engine" && kill -0 "$engine"; then
    echo "$engine" > ../ready
    echo "Model ready: http://127.0.0.1:19095 (leave this terminal open)"
    wait "$engine"
    exit 0
  fi
  kill -TERM "$engine" 2>/dev/null || true
  wait "$engine" || true
  unset engine
  tail -8 "../server-$layers.log" >&2
  if ! grep -Eiq 'out of memory|failed to allocate|alloc failed|cudaMalloc' "../server-$layers.log"; then exit 1; fi
done
exit 1
