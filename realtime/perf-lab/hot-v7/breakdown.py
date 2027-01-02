"""Medians over identical Desktop units. Timers overlap and are not additive."""
import csv, statistics as st
from pathlib import Path
path=Path(__file__).resolve().parent/'results'
with (path/'frames.csv').open() as f:
    data=list(csv.DictReader(f))
def med(sample,k):
    vals=[float(r[k]) for r in sample if r[k]!='']
    return round(st.median(vals),3) if vals else ''
summary=[]
for name in dict.fromkeys(x['name'] for x in data):
    desk=[x for x in data if x['name']==name and x['case'] in ('desk','long')]
    for case,subset in [('all',desk),('tool',[x for x in desk if x['tool']]),('other',[x for x in desk if not x['tool']])]:
        row=dict(name=name,group=case,n=len(subset))
        for k in ['ms','encoder_ms','pf','spoken_ms','nonspoken_ms','work_ms','reduce_ms','wait_ms']:
            row[k]=med(subset,k)
        summary.append(row)
with (path/'breakdown.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,summary[0].keys());w.writeheader();w.writerows(summary)
