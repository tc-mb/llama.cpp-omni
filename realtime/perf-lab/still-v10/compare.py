"""Audit full and partial replays. Run score.py first."""
import csv,sys,json,statistics as st
from pathlib import Path
p=Path(__file__).resolve().parent/'results'
def write(name, rows):
    with (p/name).open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
def read(name):return list(csv.DictReader((p/name).open()))
def obj(r):return json.loads((p/f"{r['tag']}_{r['case']}.{r['mode']}.json").read_text())
def signature(d):return [(v['unit'],v['call']) for v in d['calls']]
def spoken(d):return [(v['unit_index'],v['steps']) for v in d['output'] if v['type']=='response.spoken.delta']
def values(rows,k):return [float(x[k]) for x in rows]
def med(rows,k):return round(st.median(values(rows,k)),3)
tags=sys.argv[1:] or ['av1','av2']
data=sum((read(t+'_summary.csv') for t in tags),[])
frames=sum((read(t+'_frames.csv') for t in tags),[])
refs={r['case']:obj(r) for r in data if r['mode']=='off'}
checked=[]
for r in data:
    t,c,m=r['tag'],r['case'],r['mode']
    rr=[x for x in frames if (x['tag'],x['case'],x['mode'])==(t,c,m)]
    d=obj(r)
    assert [int(x['unit']) for x in rr]==list(range(d['commits']))
    assert all(int(x['audio'])>0 for x in rr)
    assert all((x['action']=='skip')==(int(x['vision'])==0) for x in rr)
    if m!='off':
        expected=([0,7] if c=='green' else list(range(d['commits'])) if c=='desk' else [0])
        assert [int(x['unit']) for x in rr if x['action']=='new']==expected
    if c not in refs: continue
    ref=refs[c]
    assert d['config']==ref['config'] and d['commits']==ref['commits']
    rr_out=dict(test=t,case=c,mode=m,frames=d['commits'],tools_equal=signature(d)==signature(ref),
        spoken_equal=spoken(d)==spoken(ref),order_equal=d['order']==ref['order'],kv_equal=d['kv']==ref['kv'],
        output_equal=d['output']==ref['output'] and d['output_digest']==ref['output_digest'],
        new=r['new'],skipped=r['skip'],tool_count=len(d['calls']),tool_units=r['tool_frames'],tool_ms=r['tool_ms'])
    checked.append(rr_out)
    if m=='cache' or c=='desk':
        assert all(rr_out[key] for key in ('tools_equal','spoken_equal','order_equal','kv_equal','output_equal')),rr_out
    if c=='green':
        assert signature(d)==[(7,{'name':'card_event','arguments':{'action_id':'press_button'}})]
    if c=='red':assert not d['calls']
write('validation.csv',checked)
modes=['off','cache','skip','guard']
# Keep identical frame indexes and cases. One run per mode. av2 static.cache is a repeat.
pool=[]
for mode in modes:
    group=[x for x in frames if x['tag']==(tags[-1] if mode=='guard' else tags[0]) and x['mode']==mode
           and x['case'] in ['static','text','green','short'] and int(x['unit']) and not (x['case']=='green' and x['unit']=='7')]
    if len(group)!=33:continue
    row=dict(mode=mode,n=len(group),skipped=sum(x['action']=='skip' for x in group),
             prefill_total=int(sum(values(group,'prefill_tokens'))))
    for k in ('encoder_ms','prefill_tokens','prefill_ms','decode_ms','commit_ms'):row[k]=med(group,k)
    row['over_1s']=sum(v>1000 for v in values(group,'commit_ms'))
    pool.append(row)
write('matched.csv',pool)
print('sessions',len(data),'units',len(frames),'referenced',len(checked))
for x in pool:print(x['mode'],x['skipped'],x['prefill_total'],x['commit_ms'])
