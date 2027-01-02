#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
base=$HOME/minicpm55
out=$base/perf-hot-v7/cpu/packed6
model=/dev/shm/minicpm-fa6/MiniCPM-o-5_5-Q4_K_M.gguf
test -s "$model"
export HV7_BASE="$base/perf-hot-v7/cpu"
export LD_LIBRARY_PATH="$out:$base/perf-glue/fusion:$base/build/bin"
export H7_Q6=1
date
python3 -B build.py --with-q6 > "$out/build.log" 2>&1 || { tail -15 "$out/build.log";exit 1; }
date
bash run.sh "$model" > trace1.csv
date
for n in 2 3; do "$out/bench_pack" "$model" > trace$n.csv; done
date
python3 -B ../summary.py trace1.csv trace2.csv trace3.csv > summary.csv
cat summary.csv
OMNI_V7_CPU=13 "$HV7_BASE/check" "$model" >check13.csv
OMNI_V7_CPU=5 "$HV7_BASE/check" "$model" >check5.csv
date
