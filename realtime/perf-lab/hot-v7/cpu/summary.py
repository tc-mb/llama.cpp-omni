"""Summarize the median of interleaved per-process medians."""
import sys
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path
here=Path(__file__).resolve().parent
files=[here/f'trace{x}.csv' for x in ('',2,3)] if len(sys.argv)==1 else [Path(x) for x in sys.argv[1:]]
data=defaultdict(list)
for file in files:
    for r in csv.DictReader(file.open()):
        data[(r['mode'],r['weight'],int(r['variant']))].append(float(r['median_us']))
variants=sorted({k[2] for k in data})
writer=csv.writer(sys.stdout)
writer.writerow(['mode','weight']+[str(x)+'_median_us' for x in variants]+[str(x)+'_speedup' for x in variants if x])
for mode,key in sorted({k[:2] for k in data}):
    rows=[data[mode,key,j] for j in variants]
    assert all(len(vals)==len(files) for vals in rows)
    z=[st.median(vals) for vals in rows]
    writer.writerow([mode,key]+z+[round(z[0]/x,4) for x in z[1:]])
