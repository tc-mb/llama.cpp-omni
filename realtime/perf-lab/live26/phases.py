"""Reconcile clean/NSys host stage prints with per-frame gateway metrics."""
import csv
import json
import re
import statistics as stats
import sys
from pathlib import Path
from collections import defaultdict

HERE=Path(__file__).resolve().parent
R=HERE/"results"
sys.path.insert(0,str(HERE.parent/"duplex"))
from compare import read,spoken,tools
RUNS={
    "ns": ["warmV4","ns_short","ns_green","ns_text","ns_desk"],
    "normal": ["cold","run_short","run_green","run_text","run_desk","cap_text","cap_green","repeat_short"]
}
def stages(mode):
    log=(R/(mode+".log")).read_text(encoding="utf8")
    enc=re.findall(r'encoder index=(\d+) VPM=([\d.]+)ms APM=([\d.]+)ms wall=([\d.]+)ms',log)
    pre=re.findall(r'prefill \(fused\) n_past=(\d+)->(\d+) pos=\+\d+ tokens=(\d+) ms=([\d.]+)',log)
    sp=re.findall(r'decode \(fc spoken\) n_past=(\d+)->(\d+) tokens=(\d+) ms=([\d.]+)',log)
    ns=re.findall(r'decode \(fc non-spoken\) n_past=(\d+)->(\d+) tokens=(\d+) ms=([\d.]+) steps=(\d+)',log)
    out=[]
    assert len(enc)==len(pre)==len(sp)==len(ns),(len(enc),len(pre),len(sp),len(ns))
    for tag in RUNS[mode]:
        d=read(R/(tag+'.json'))
        data=[]
        ndone=defaultdict(list)
        for e,i,t in d["timing"]:
            if e=="response.tool_call.done":ndone[i].append(t)
        for i,m in enumerate(d["unit_metrics"]):
            j=len(out)
            assert int(enc[j][0])==i+2 and m["unit_index"]==i
            assert int(ns[j][1])==d["kv"][i] and int(ns[j][-1])==m["non_spoken_steps"]
            assert pre[j][1]==sp[j][0] and sp[j][1]==ns[j][0]
            assert m["n_tts_tokens"]==0
            events=[s.get("text","") for e in d["output"] if e["type"]=="response.think.delta" and e["unit_index"]==i for s in e.get("steps",[])]
            row=dict(run=tag,frame=i,kv=d["kv"][i],client=d["commit_latency_ms"][i],
                     backend=round(m["wall_clock_ms"],2),lead=round(m["av_submit_lead_ms"],2),
                     front=round(m["queue_wait_ms"],2),generate=round(m["generate_ms"],2),
                     vpm=float(enc[j][1]),apm=float(enc[j][2]),av=float(enc[j][-1]),
                     pre_n=int(pre[j][2]),pre_ms=float(pre[j][-1]),
                     sp_positions=int(sp[j][2]),sp_ms=float(sp[j][-1]),ns_positions=int(ns[j][2]),
                     ns_ms=float(ns[j][3]),ns_steps=int(ns[j][-1]),think_parts=len(events),
                     whitespace_parts=sum(t.isspace() for t in events),
                     done=ndone[i][0] if ndone[i] else "")
            data.append(row)
            out.append(row)
        print(tag,'init',d["init_s"],'p50 max late',stats.median(d['commit_latency_ms']),max(d['commit_latency_ms']),
              sum(t>1000 for t in d["commit_latency_ms"]),'digest',d['output_digest'][:12],'tools',tools(d))
        print('frame client av pre sp ns steps think white done lead')
        for row in data:
            if row["client"]>900 or row["done"] or (tag.endswith("text") and row["frame"]<3) or (tag.endswith("green") and row['frame']==3):
                print(*(row[k] for k in "frame client av pre_ms sp_ms ns_ms ns_steps think_parts whitespace_parts done lead".split()))
    assert len(out)==len(enc)
    with (R/(mode+"_stages.csv")).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=out[0])
        w.writeheader()
        w.writerows(out)
    return out


def verify():
    def get(tag):return read(R/(tag+'.json'))
    for suffix in ['short','desk','text','green']:
        a,b=get('ns_'+suffix),get('run_'+suffix)
        assert a["config"]==b["config"]
        for field in ["kv","output","order"]:
            assert a[field]==b[field],(suffix,field)
    a=get("run_short")
    for tag in ['warmV4','cold','repeat_short']:
        b=get(tag)
        assert all(a[k]==b[k] for k in ['kv','output','order'])
    raw=json.loads((R/'clean1.json').read_text())
    assert raw["output"]==a["output"] and raw["kv"]==a["kv"]
    for name in ('text','green'):
        a,b=get('run_'+name),get('cap_'+name)
        if name=='green':assert a['config']['media_hash']==b['config']['media_hash']
        print('limit test',name,'same external text',spoken(a)==spoken(b),'same tools incl. unit',tools(a)==tools(b),
              'same KV',a['kv']==b['kv'],'output digest equal',a['output_digest']==b['output_digest'])
    print("verified")

if __name__=='__main__':
    if not __debug__:raise RuntimeError("Run without -O")
    stages("ns")
    if (R/'normal.log').exists():
        stages("normal")
        verify()
