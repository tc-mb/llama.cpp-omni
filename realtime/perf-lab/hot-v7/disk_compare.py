"""Cross-check the actual D-drive replay against the previous D-drive run."""
import csv,json,statistics as st
from pathlib import Path
here=Path(__file__).resolve().parent
old=here.parent/'hot-v6/results'
new=here/'results'
cases=['desk','green','long','short','text']
def get(d,tag):
    return json.loads((d/f'disk1_{tag}.json').read_text(encoding='utf-8-sig'))
def rows(d,filename):
    with (d/filename).open() as f:
        return [x for x in csv.DictReader(f) if x['name']=='disk1']
out=[]
for c in cases:
    a,b=get(old,c),get(new,c)
    assert all(a[k]==b[k] for k in ['config','kv','order','output_digest','output']),c
    assert [(x['unit'],x['call']) for x in a['calls']]==[(x['unit'],x['call']) for x in b['calls']],c
for d,title in [(old,'v6_previous'),(new,'v7')]:
    scores={x['case']:x for x in rows(d,'compare.csv')}
    v,=rows(d,'validation.csv')
    desktop=scores['Desktop']
    out.append(dict(version=title,**{k:desktop[k] for k in ('n','p50','p95','max','over','prefill','tool_med','tools','wait_ms','min_free')},
        **{k:v[k] for k in ('cold','green_init_s','long_init_s','green_ms','text_45_step_ms')},
        all_over=scores['All']['over'],all_max=scores['All']['max']))
with (new/'disk_compare.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,out[0].keys());w.writeheader();w.writerows(out)
