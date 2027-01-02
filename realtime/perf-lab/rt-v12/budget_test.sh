#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exe=$(mktemp /tmp/rt12-budget.XXXXXXXX)
trap 'rm -f -- "$exe"' EXIT
g++ -std=c++17 -O1 -g -Wall -Wextra -Werror -no-pie -fno-omit-frame-pointer \
    -fsanitize=address,undefined -fno-sanitize-recover=all budget_test.cpp -o "$exe"
"$exe" "$HOME/minicpm55/perf-hot-v6/two.tsv" "$HOME/minicpm55/perf-rt-v12/wide.tsv"
