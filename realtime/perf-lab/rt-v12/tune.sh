#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
r=$HOME/minicpm55
out=$r/perf-rt-v12
cu=/usr/local/cuda-12.8
if [[ $1 == build ]];then
    g++ -std=c++17 -O3 -I"$r/partial/include" -I"$r/partial/ggml/include" -I../hot-v7/runtime tune.cpp -L"$r/build/bin" -lllama -lggml-cpu -lggml-base -L"$r/perf-hot-v7" -lhot_v6 -Wl,-rpath-link,"$r/build/bin:$r/perf-hot-v7:$cu/lib64" -o "$out/tune"
    exit 0
fi
test "$1" == run
exec 8>"$r/instance.lock"
flock -n 8
exec 9>"$r/pruned-lt05/runtime.lock"
flock -n 9
test -z "$(ss -Hlnt '( sport = :19095 or sport = :19096 )')"
"${WIN_PYTHON:-python.exe}" -B -c 'import psutil;assert not any(c.laddr and c.laddr.port==8066 and c.status==psutil.CONN_ESTABLISHED for c in psutil.net_connections("tcp"))'
read free util < <(nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits|tr -d ,)
echo "free=$free util=$util"
((free>12000 && util<60))
ulimit -c 0
export LD_LIBRARY_PATH="$r/perf-sm-v11/gdn:$r/perf-decode-v8/cpu:$r/perf-hot-v7:$r/perf-hot-v6:$r/perf-head5:$r/perf-gdn5:$r/perf-glue/fusion:$r/perf-pool:$r/build/bin:/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib"
export OMNI_V7_CPU=13 H7_Q6=1 GGML_CPU_MINICPM_VNNI=1 H8_CPU=1 H8_COUNT=1 OMNI_GDN_VIEW=1
export OMP_NUM_THREADS=8 CPM_CUDA_GRAPHS=128 OMNI_DENSE4=2 OMNI_GDN5=1
export GGML_CUDA_MINICPM_MMQ=16 GGML_CUDA_MINICPM_CUTLASS=109 GGML_CUDA_MINICPM_TOPK=1
export GGML_MINICPM_ASYNC=1 GGML_MINICPM_FUSE=1 GGML_MINICPM_REDUCE=1
export H6_PLAN=$out/wide.tsv H6_MIN=2 H6_LIMIT=0 H6_BALANCED=0 H7_PACK=0 H6_TRACE=1
unset OMNI_BENCH_CSV H7_SWEEP H7_PROFILE
"$out/tune" /dev/shm/minicpm-fa6/MiniCPM-o-5_5-Q4_K_M.gguf > "$out/threads.csv" 2> "$out/threads.log" || { tail -5 "$out/threads.log";exit 2; }
test "$(wc -l <"$out/threads.csv")" == 69
cp "$out/threads.csv" results/threads.csv
python3 -B - <<'PY'
import csv,statistics as st
rr=list(csv.DictReader(open('results/threads.csv')))[4:]
for t in ('6','8','10','12'):
    d=[s for s in rr if s['threads']==t]
    print(t, {k:round(st.median(float(r[k]) for r in d),3) for k in ('pf_ms','control_ms','one_ms','total_ms')})
PY
