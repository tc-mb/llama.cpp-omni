"""Check logical events across all five replay loads and get exact timings."""
from pathlib import Path
import json,re,statistics as st,sys,csv
d=Path(__file__).resolve().parent/'results'
cases=['desk','green','long','short','text']
def read(name,tag):
    return json.loads((d/f'{name}_{tag}.json').read_text(encoding='utf-8-sig'))
def report(name):
    items=[c for c in cases if (d/f'{name}_{c}.json').is_file()]
    assert items==cases[:3] or items==cases
    data=[read(name,c) for c in items]
    refs=[read('base1',c) for c in items]
    assert [v['commits'] for v in data]==[16,12,30,4,8][:len(items)]
    assert all(not v['unfinished'] for v in data)
    same={key:all(v[key]==b[key] for v,b in zip(data,refs)) for key in ['config','order','kv','output_digest','output']}
    same['tool_args']=all([(c['unit'],c['call']) for c in v['calls']]==[(c['unit'],c['call']) for c in b['calls']] for v,b in zip(data,refs))
    l=(d/(name+'.log')).read_text()
    assert 'CUDA error' not in l
    hot=list(re.finditer(r'\[hot6\] frame=(\d+) pf=(\d+)/(\d+) tail=(\d+)/(\d+).*?H2D=([.\d]+) published=(\d+)',l))
    if hot:
        assert [int(a[1]) for a in hot]==list(range(1,1+sum(x['commits'] for x in data)))
        assert all(int(a[2])<=int(a[3]) and int(a[4])<=int(a[5]) for a in hot)
    times=re.findall(r'llm decode \(fc non-spoken\).*?tokens=(\d+) ms=([.\d]+) steps=(\d+)',l)
    print(name,same)
    return dict(name=name,cases=len(data),**same,cold=data[0]['init_s'],green_init_s=data[1]['init_s'],long_init_s=data[2]['init_s'],
        green_ms=next(t for k,i,t in data[1]['timing'] if k=='response.tool_call.done' and i==7),
        short_to_tool_s=data[3]['calls'][0]['at_s'] if len(data)>3 else '',text_first_ms=data[4]['commit_latency_ms'][0] if len(data)>4 else '',
        text_45_step_ms=next((ms for n,ms,steps in times if steps=='45'),''),
        published_before_last=int(hot[-1][7]) if hot else 0)
if __name__=='__main__':
    rows=[report(x) for x in sys.argv[1:]]
    with open(d/'validation.csv','w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader();w.writerows(rows)
    if any(not all(r[k] for k in ("config","order","kv","output_digest","output","tool_args")) for r in rows):
        raise SystemExit("Replay differs from base1. Inspect results/validation.csv.")
