"""Pool the first and reverse-order replications, reporting matched tests only."""
from pathlib import Path
import csv,json,statistics as st,math
root=Path(__file__).resolve().parent/'results'
rows=list(csv.DictReader(open(root/'frames.csv')))
check=list(csv.DictReader(open(root/'checks.csv')))
m=lambda a:round(st.median(a),2)
def agg(name,tags):
    group=[r for r in rows if r['tag'] in tags and int(r['idx'])<5]
    assert len(group)==44*len(tags)
    chosen=[r['slots'] for r in check if r['tag'] in tags]
    assert len(set(chosen))==1,chosen
    t=lambda key,case=None:[float(r[key]) for r in group if r[key] and (not case or case==r['case'])]
    short=[]
    for tag in tags:
        for seq in ('00-short','04-short'):
            d=json.load(open(root/tag/(seq+'.json')))
            assert d['summary']['inside_button_bbox']==[True] and len(d['calls'])==1
            short.append(1000*d['calls'][0]['at_s']-d['send_late_ms'][0])
    first=[float(r['ns']) for r in group if r['case']=='text' and r['i']=='0']
    desk=t('commit','desk')
    return dict(profile=name,slots=chosen[0],frames=len(group),desk_frames=len(desk),
        desk_ms=m(desk),desk_p95=sorted(desk)[math.ceil(len(desk)*.95)-1],desk_worst=max(desk),desk_late=sum(v>1000 for v in desk),
        desk_pf=m(t('pf','desk')),desk_tool=m(t('tool_ms','desk')),short_frame=m(t('tool_ms','short')),
        short_start=m(short),green_frame=m(t('tool_ms','green')),text45_ms=m(first),text_steps_s=round(45000/m(first),2),
        mean_ms=round(st.mean(t('commit')),2),late=sum(v>1000 for v in t('commit')),decode_ms=round(sum(t('decode')),2))
out=[agg('v10',['a1','a2']),agg('v12',['c1','auto1'])]
with (root/'paired.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,out[0].keys(),lineterminator='\n')
    w.writeheader();w.writerows(out)
print((root/'paired.csv').read_text())
