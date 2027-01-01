"""Check logical events across all five replay loads and get exact timings."""
from pathlib import Path
import json,re,statistics as st,sys,csv
d=Path(__file__).resolve().parent/'results'
cases=['desk','green','long','short','text']
def read(name,tag):
    return json.loads((d/f'{name}_{tag}.json').read_text(encoding='utf-8-sig'))
def report(name):
    data=[read(name,c) for c in cases]
    refs=[read('base1',c) for c in cases]
    assert [v['commits'] for v in data]==[16,12,30,4,8]
    assert all(not v['unfinished'] for v in data)
    same={key:all(v[key]==b[key] for v,b in zip(data,refs)) for key in ['config','order','kv','output_digest','output']}
    same['tool_args']=all([(c['unit'],c['call']) for c in v['calls']]==[(c['unit'],c['call']) for c in b['calls']] for v,b in zip(data,refs))
    l=(d/(name+'.log')).read_text()
    assert 'CUDA error' not in l
    hot=list(re.finditer(r'\[hot6\] frame=(\d+) pf=(\d+)/(\d+) tail=(\d+)/(\d+).*?H2D=([.\d]+) published=(\d+)',l))
    if hot:
        assert [int(a[1]) for a in hot]==list(range(1,71))
        assert all(int(a[2])<=int(a[3]) and int(a[4])<=int(a[5]) for a in hot)
    times=re.findall(r'llm decode \(fc non-spoken\).*?tokens=(\d+) ms=([.\d]+) steps=(\d+)',l)
    print(name,same)
    return dict(name=name,**same,cold=data[0]['init_s'],green_init_s=data[1]['init_s'],long_init_s=data[2]['init_s'],
        green_ms=next(t for k,i,t in data[1]['timing'] if k=='response.tool_call.done' and i==7),
        short_to_tool_s=data[3]['calls'][0]['at_s'],text_first_ms=data[4]['commit_latency_ms'][0],
        text_45_step_ms=next((ms for n,ms,steps in times if steps=='45'),''),
        published_before_last=int(hot[-1][7]) if hot else 0)
if __name__=='__main__':
    rows=[report(x) for x in sys.argv[1:]]
    with open(d/'validation.csv','w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader();w.writerows(rows)
