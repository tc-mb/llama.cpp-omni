#!/bin/bash
set -eu
cd ~/minicpm55
if test -s supervisor.pid; then
    read -r pid < supervisor.pid
    if [[ "$(readlink /proc/$pid/fd/9)" = "$PWD/instance.lock" ]]; then
        kill -TERM "$pid"
    fi
fi
