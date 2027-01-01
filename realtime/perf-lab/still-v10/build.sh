#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out=$HOME/minicpm55/perf-still-v10
mkdir -p "$out"
if [[ -n $(ss -Hlnt '( sport = :19095 )') ]];then echo "19095 in use";exit 1;fi
for s in *.sh;do bash -n "$s";done
g++ -std=c++17 -Wall -Wextra -O1 test.cpp -o "$out/test"
"$out/test"
python3 -B build.py
cp series.sh trial.sh "$out/"
cp stop_trial.sh "$out/stop.sh"
