"""Paired sample identity and timers from the same server process, excluding warmup."""
from pathlib import Path
import csv,json,statistics as st,re,sys
tag,item=sys.argv[1:3]
p=Path(__file__).resolve().parent/'results'
log=(Path.home()/'minicpm55/perf-handoff-v9'/f'{tag}.log').read_bytes().split(b'\n')
ref=json.loads((p/f'base1_{item}.json').read_text())
rows=[]
for m in csv.DictReader((p/f'{tag}.index').open()):
    i=int(m['i'])
    text=b'\n'.join(log[int(m['start']):int(m['end'])]).decode(errors='replace')
    case=json.loads((p/f'{tag}_{item}{i}.json').read_text())
    assert all(case[k]==ref[k] for k in ('config','order','output','output_digest','kv','unfinished','commits'))
    assert [(v['unit'],v['call']) for v in case['calls']]==[(v['unit'],v['call']) for v in ref['calls']]
    assert all(not x.get('n_tts_tokens',0) for x in case['unit_metrics'])
    spoken=[float(x) for x in re.findall(r'llm decode \(fc spoken\).*?ms=([\d.]+)',text)]
    other=re.findall(r'llm decode \(fc non-spoken\).*?tokens=(\d+) ms=([\d.]+) steps=(\d+)',text)
    assert len(other)==len(spoken)==case['commits']
    j=1 if item=='short' else 0
    nt,ms,steps=other[j]
    if item=='text': assert nt=='48' and steps=='45'
    tools=[t for k,u,t in case['timing'] if k=='response.tool_call.done']
    total=sum(spoken)+sum(float(a[1]) for a in other)
    r=dict(i=i,mode=int(m['mode']),same=True,total_ms=round(total,2),tokens=nt,steps=steps,span_ms=float(ms),
       commit_ms=case['commit_latency_ms'][j],tool_ms=round(st.median(tools),2) if tools else 0,
       rank=int('[h9] rank=' in text),early=int('[h9] early=' in text),planned=int('[h9] plans=' in text),pull=int('[h9] mapped=29/29' in text))
    assert r['rank']==int(bool(r['mode']&8)) and r['planned']==int(bool(r['mode']&4))
    assert r['early']==int(bool(r['mode']&2)) and r['pull']==int(bool(r['mode']&1))
    rows.append(r)
with (p/f'{tag}_cross.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
if 'current' in sys.argv: print(rows[-1])
else:
    for mode in sorted(set(r['mode'] for r in rows[1:])):
        group=[r for r in rows[1:] if r['mode']==mode]
        print(mode,len(group),{k:round(st.median(r[k] for r in group),2) for k in ('total_ms','span_ms','commit_ms','tool_ms')})
