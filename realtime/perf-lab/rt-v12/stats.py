"""Trial comparisons. The last two D-drive sessions are reported separately."""
from pathlib import Path
import csv,statistics as st,math
root=Path(__file__).resolve().parent/'results'
def read(name):
    with (root/name).open() as f:return list(csv.DictReader(f))
def write(name,rows):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
a=read('frames.csv')
checks=read('checks.csv')
s=[]
for tag in dict.fromkeys(x['tag'] for x in a):
    g=[r for r in a if r['tag']==tag and int(r['idx'])<5]
    if g and g[0]['mode']=='low': continue
    assert len(g)==44
    def col(k,c=None):return [float(x[k]) for x in g if x[k] and (c is None or c==x['case'])]
    def med(k,c=None):return round(st.median(col(k,c)),3)
    def q95(k,c=None):
        vals=sorted(col(k,c));return vals[math.ceil(.95*len(vals))-1]
    first=next(x for x in g if x['case']=='text' and x['i']=='0')
    assert first['steps']=='45'
    b=[r for r in checks if r['tag']==tag]
    assert all(r[k]=='True' for r in b for k in r if k.startswith('same_'))
    s.append(dict(tag=tag,mode=g[0]['mode'],init_s=b[0]['init_s'],free_mib=b[0]['min_free'],desk_hot=med('hot_pct','desk'),
        desk_pf=med('pf','desk'),desk_commit=med('commit','desk'),desk_p95=q95('commit','desk'),
        desk_tool=med('tool_ms','desk'),short_first=col('tool_ms','short')[0],short_last=col('tool_ms','short')[1],
        green=med('tool_ms','green'),text45_ms=first['ns'],text_steps_s=round(45000/float(first['ns']),2),
        commit_avg=round(st.mean(col('commit')),3),over=sum(t>1000 for t in col('commit')),decode_sum=round(sum(col('decode')),2)))
write('compare.csv',s)
print((root/'compare.csv').read_text())
t=read('threads.csv');assert len(t)==68
for j in range(17):
    assert {r['threads'] for r in t[j*4:j*4+4]}=={'6','8','10','12'}
write('thread_summary.csv',[dict(threads=x,**{k:round(st.median(float(d[k]) for d in t[4:] if int(d['threads'])==x),4) for k in ('pf_ms','control_ms','one_ms','total_ms')}) for x in (6,8,10,12)])
