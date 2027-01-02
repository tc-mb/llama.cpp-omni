#!/bin/bash
set -euo pipefail
/usr/local/cuda-12.8/bin/cuobjdump --dump-sass "$HOME/minicpm55/perf-sm-v11/pair.o" | c++filt | awk '
  BEGIN { print "kernel,IDP.4A,LDG,IMMA,HMMA" }
  /Function :/ { if (k) print k","a","b","c","d; k=$0; gsub(/\(anonymous namespace\)::/, "", k);sub(/\(.*/, "", k);sub(/.*Function : /,"",k);gsub(/, /,"_",k);a=b=c=d=0 }
  /IDP\.4A/ {a++}
  / LDG\./ {b++}
  / IMMA\./ {c++}
  / HMMA\./ {d++}
  END { if(k)print k","a","b","c","d }'
