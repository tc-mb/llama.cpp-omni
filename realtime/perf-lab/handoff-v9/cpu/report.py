"""Summarize same-input round-trip tests, no live inference."""
from pathlib import Path
import csv,statistics as st
p=Path(__file__).resolve().parent
rows=[]
for mode in [1,2,3]:
    for layer in ('0','5'):
        for name,reps in [('cold',[1,2]),('paired',[3])]:
            def load(rep):
                data=list(csv.DictReader((p/f'rank{mode}_rep{rep}.csv').open()))
                assert len(data)==20 and all(int(r['checked_values'])>0 for r in data)
                chosen=[r for r in data if r['layer']==layer and r['n']=='1' and r['mask']=='0' and r['alias']=='0']
                assert [int(x['H9_RANK']) for x in chosen]==[0,mode]
                return chosen
            results=list(map(load,reps))
            out=dict(mode=mode,layer=layer,kind=name)
            for k in ['p50_us','p95_us']:
                b=st.median(float(x[0][k]) for x in results)
                c=st.median(float(x[1][k]) for x in results)
                out.update({k+'_base':round(b,3),k:round(c,3),k+'_cut_pct':round(100*(1-c/b),2)})
            rows.append(out)
with (p/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
