#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exe=$(mktemp /tmp/sm11-layout.XXXXXXXX)
trap 'rm -f -- "$exe"' EXIT
g++ -O1 -g -std=c++17 -Wall -Wextra -Werror -fno-omit-frame-pointer -no-pie \
    -fsanitize=address,undefined -fno-sanitize-recover=all \
    -I../hot-v7/runtime layout_test.cpp -o "$exe"
"$exe"
