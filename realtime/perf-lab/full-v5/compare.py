"""Compare saved v5 replays from the same AV client. No live service calls."""
import json,csv,statistics as st,math
from pathlib import Path
base=Path(__file__).resolve().parent
dest=base/"results"
ref=base.parent/"next/results"
cases=[("cold","short0"),("text","text"),("green","green"),("desk","desk"),("hot1","short1"),("hot2","short2"),("long","Long")]
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def summarize(case,ver,d):
    commits=d["commit_latency_ms"]
    assert d["commits"]==len(commits)==d["config"]["seconds"]
    if case!="long": assert len(commits)==len(d["unit_metrics"])
    assert all(m.get("n_tts_tokens",0)==0 for m in d.get("unit_metrics",[]))
    assert not d["unfinished"]
    done=[round(v,2) for key,i,v in d["timing"] if key=="response.tool_call.done"]
    steps=[m["non_spoken_steps"] for m in d.get("unit_metrics",[])]
    speak=''.join(step.get('text','') for e in d['output'] if e['type']=='response.spoken.delta' for step in e.get('steps',[]))
    acts=[(a['unit'],a['call']) for a in d['calls']]
    return dict(case=case,weights=ver,init_s=d['init_s'],units=len(commits),first_ms=commits[0],
        median_ms=round(st.median(commits),2),p95_ms=sorted(commits)[math.ceil(.95*len(commits))-1],
        max_ms=max(commits),over_1s=sum(t>1000 for t in commits),send_late_max_ms=max(d["send_late_ms"]),
        first_call_s=d["calls"][0]["at_s"] if d['calls'] else '',tool_ms=done,
        kv_first=d["kv"][0],non_spoken_steps=steps,spoken=speak,tools=acts)
def main():
    rows=[]
    for case,old in cases:
        a=read(ref/('live_'+old+'.json'))
        b=read(dest/(case+'.json'))
        assert a['config']==b['config'] and a['order']==b['order']
        for name,d in [('7038',a),('10240',b)]:
            r=summarize(case,name,d)
            rows.append(r)
            print(case,name,r['init_s'],r['median_ms'],r['max_ms'],r['over_1s'],r['first_call_s'],r['tool_ms'],str(r['tools'])[:135],r['spoken'][:36])
    with (dest/'compare.csv').open('w',newline='',encoding='utf-8-sig') as h:
        w=csv.DictWriter(h,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
    if (dest/'gpu.csv').exists():
        with (dest/'gpu.csv').open() as h:
            data=list(csv.reader(h))
        print('whole GPU MiB',len(data),'samples, peak used', max(int(x[1]) for x in data), 'min free',min(int(x[2]) for x in data))
if __name__=='__main__':main()
