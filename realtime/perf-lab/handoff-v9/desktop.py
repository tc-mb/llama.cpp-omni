"""Compare matching, warm Desktop replays. All timings in ms."""
from pathlib import Path
import csv,json,re,statistics as st
from math import ceil
p=Path(__file__).resolve().parent/'results'
import sys
tag=sys.argv[1] if len(sys.argv)>1 else 'xdesk1'
data=list(csv.DictReader((p/f'{tag}_cross.csv').open()))
assert [int(r['mode']) for r in data[1:]]==[0,5,5,0] and all(r['same']=='True' for r in data)
log=(p/f'{tag}.log').read_text()
def vals(pattern):
    values=[float(t) for t in re.findall(pattern,log)]
    assert len(values)==16*len(data)
    return values
sp=vals(r'llm decode \(fc spoken\).*?ms=([\d.]+)')
other=vals(r'llm decode \(fc non-spoken\).*?ms=([\d.]+)')
pf=vals(r'llm prefill \(fused\).*?ms=([\d.]+)')
rows=[]
for r in data[1:]:
    i=int(r['i'])
    d=json.load(open(p/f'{tag}_desk{i}.json'))
    ts={j:t for k,j,t in d['timing'] if k=='response.tool_call.done'}
    for j,ms in enumerate(d['commit_latency_ms']):
        idx=i*16+j
        rows.append(dict(session=i,mode=int(r['mode']),unit=j,commit=ms,
            tool=ts.get(j,''),decode=round(sp[idx]+other[idx],2),prefill=pf[idx]))
def write(name,rows):
    with (p/f'{tag}_{name}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
write('frames',rows)
stats=[]
for mode in [0,5]:
    rr=[r for r in rows if r['mode']==mode]
    def times(k):return [r[k] for r in rr if r[k]!='']
    def med(k): return round(st.median(times(k)),3)
    elapsed=times('commit')
    stats.append(dict(mode=mode,n=len(elapsed),p50=med('commit'),p95=sorted(elapsed)[ceil(len(elapsed)*.95)-1],
        max=max(elapsed),over=sum(t>1000 for t in elapsed),prefill=med('prefill'),decode=med('decode'),
        decode_sum=round(sum(times('decode')),2),calls=len(times('tool')),tool_p50=med('tool')))
write('summary',stats)
for r in stats:print(r)
