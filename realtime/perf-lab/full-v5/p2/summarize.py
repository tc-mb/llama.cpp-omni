"""Offline summary for this P2 retest. No device or network calls."""
import json, csv, statistics as st, math
from pathlib import Path
from collections import Counter
base=Path(__file__).resolve().parent/"results"
def metrics(vals):
    return dict(frames=len(vals),p50_ms=round(st.median(vals),2),p95_ms=sorted(vals)[math.ceil(len(vals)*.95)-1],max_ms=max(vals),over_1s=sum(t>1000 for t in vals))
av=[]; desktop=[]; calls=[]; out={}
for name in ["on1_short","on1_text","off1_short","off1_text","off1_green","off1_desk","off1_green2","off1_long"]:
    d=json.loads((base/(name+".json")).read_text(encoding="utf-8-sig"))
    v=d["commit_latency_ms"]
    assert len(v)==d["commits"]==d["config"]["seconds"] and not d["unfinished"]
    assert all(m.get("n_tts_tokens",0)==0 for m in d.get("unit_metrics",[]))
    t=[(k,ms) for key,k,ms in d["timing"] if key=="response.tool_call.done"]
    out[name]=dict(**metrics(v),init_s=d["init_s"],tool_unit_ms=t,first_kv=d['kv'][0],last_kv=d['kv'][-1])
    if name.startswith('off1_'): av+=v
    if name in ('off1_desk','off1_long'):
        desktop+=v
        calls+=[ms for _,ms in t]
out["off1_all"]=metrics(av)
out["off1_desktop"]=dict(**metrics(desktop),tool_p50_ms=st.median(calls))
for tag in ["on1","off1","memory","matrix"]:
    with (base/(tag+".csv")).open() as f:
        rows=list(csv.reader(f,skipinitialspace=True))
    out[tag+"_gpu"]=dict(samples=len(rows),pstate=Counter(r[1] for r in rows),p2_mem_MHz=Counter(r[3] for r in rows if r[1]=='P2'),
        max_temp_C=max(int(r[7]) for r in rows),min_free_MiB=min(int(r[5]) for r in rows),max_used_MiB=max(int(r[4]) for r in rows))
(base/"summary.json").write_text(json.dumps(out,indent=2))
for k,v in out.items():print(k,v)
