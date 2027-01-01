"""Check guarded speculative verification, including slot boundaries."""
from pathlib import Path
import sys,csv,re,json
tag=sys.argv[1]
d=Path(__file__).resolve().parent/'results'
log=(d/(tag+'.log')).read_text()
sections=re.split(r'\[rt8\] bits=([37]) unit=0\n',log)[1:]
assert len(sections)==12
out=[]
for i,case in enumerate(('F051','F048','F127')):
    def read(mode):return json.loads((d/f'{tag}_{case}.{mode}.json').read_text(encoding='utf-8-sig'))
    old,new=read(3),read(7)
    same={k:old[k]==new[k] for k in ('config','kv','order','output','output_digest','unfinished')}
    for j in (2*i,2*i+1):
        bits,part=sections[2*j:2*j+2]
        value=read(bits)
        times=re.findall(r'llm decode \(fc non-spoken\).*?ms=([\d.]+) steps=(\d+)',part)
        assert not value['unfinished'] and len(times)==value['commits']==value['config']['seconds']
        out.append(dict(case=case,bits=bits,frames=len(times),steps=sum(int(n) for m,n in times),
            nonspoken_ms=round(sum(float(m) for m,n in times),1),peak=max(value['commit_latency_ms']),
            over=sum(ms>1000 for ms in value['commit_latency_ms']),proposals=part.count('[wire] begin spaces'),
            misses=part.count('[wire] mismatch'),**same))
with (d/(tag+'_checks.csv')).open('w',newline='') as f:
    w=csv.DictWriter(f,out[0].keys());w.writeheader();w.writerows(out)
if any(not x['output'] or not x['kv'] or not x['order'] for x in out):
    raise SystemExit('Observed a mismatch. Do not enable speculative whitespace verification.')
