"""Compare only runs with identical media / tool-result ordering."""
from pathlib import Path
import sys, csv, re, json
d=Path(__file__).resolve().parent/'results'
t=sys.argv[1]
s=(d/(t+'.log')).read_text()
secs=re.split(r'\[rt8\] bits=([03]) unit=0\n',s)[1:]
assert len(secs)>=12
out=[]
for j,case in enumerate(('F051','F048','F127')):
    def get(bits):return json.loads((d/f'{t}_{case}.{bits}.json').read_text(encoding='utf-8-sig'))
    a,b=get(0),get(3)
    same={k:a[k]==b[k] for k in ('order','simulated_screen_stages','kv','output_digest','output','spoken','proxy_matches')}
    same['tool_args']=[(c['unit'],c['call']) for c in a['calls']]==[(c['unit'],c['call']) for c in b['calls']]
    for i,v in enumerate((a,b)):
        bits,sec=secs[j*4+i*2:j*4+i*2+2]
        assert int(bits)==3*i
        times=re.findall(r'llm decode \(fc non-spoken\).*?ms=([\d.]+) steps=(\d+)',sec)
        assert not v['unfinished'] and len(times)==v['commits']==v['config']['seconds']
        assert v['actual_reward'] is None
        out.append(dict(case=case,bits=bits,frames=len(times),calls=len(v['calls']),valid=sum(int(x['valid']) for x in v['calls']),proxy=sum(v['proxy_matches']),
            nonspoken_ms=round(sum(float(m) for m,n in times),1),peak=max(v['commit_latency_ms']),
            over=sum(ms>1000 for ms in v['commit_latency_ms']),groups=sec.count('[wire] begin '),
            misses=sec.count('[wire] mismatch'),**same))
with (d/(t+'_checks.csv')).open('w',newline='') as f:
    w=csv.DictWriter(f,out[0].keys());w.writeheader();w.writerows(out)
if not all(all(x[k] for k in ('order','simulated_screen_stages','kv','output_digest','output','spoken','proxy_matches','tool_args')) for x in out):
    raise SystemExit('Check inputs, wire order, and model outputs before deployment')
