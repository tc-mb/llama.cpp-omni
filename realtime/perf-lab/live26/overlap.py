"""Offline overlap measured on device, by correlation ID. No time attributed by API duration."""
from gpu import merged,elapsed,intersection
from collections import defaultdict
from pathlib import Path
from bisect import bisect_right
import csv,sys,sqlite3

def run(db):
    rows=list(csv.DictReader((Path(__file__).resolve().parent/'results/cuda/calls.csv').open()))
    calls=defaultdict(list)
    for r in rows:
        calls[int(r["globalTid"])].append((int(r["start_ns"]),int(r["end_ns"]),r["tag"].startswith("decode/embd/")))
    ids={}
    for tid,windows in calls.items():
        starts=[w[0] for w in windows]
        for t,corr in db.execute("SELECT start,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE globalTid=?",(tid,)):
            i=bisect_right(starts,t)-1
            if i>=0 and t<windows[i][1] and corr:
                key=(tid>>24,corr)
                assert key not in ids
                ids[key]=windows[i][2]
    periods=defaultdict(list)
    for kind in ("KERNEL","MEMCPY","MEMSET"):
        for a,b,pid,corr in db.execute("SELECT start,end,globalPid,correlationId FROM CUPTI_ACTIVITY_KIND_"+kind):
            key=pid>>24,corr
            if key in ids:
                group="prefill" if ids[key] else "decode"
                periods[group,"all"].append((a,b))
                if kind=="KERNEL":
                    periods[group,"kernel"].append((a,b))
    assert sum(int(r['kernel_n']) for r in rows)==sum(len(periods[g,'kernel']) for g in ('prefill','decode'))
    for what in ("kernel","all"):
        a,b=[merged(periods[group,what]) for group in ("prefill","decode")]
        print(what,'(ms) prefill union',elapsed(a)/1e6,'decode union',elapsed(b)/1e6,
              'device overlap',intersection(a,b)/1e6)
    print('all selected calls',len(rows),'cpu graph ms',sum(float(r['cpu_graph_ms']) for r in rows),
          'cpu graph overlap with selected GPU ms', sum(float(r['cpu_any_gpu_overlap_ms']) for r in rows))

if __name__=='__main__':
    with sqlite3.connect(Path(sys.argv[1]).resolve().as_uri()+'?mode=ro',uri=True) as db:
        run(db)
