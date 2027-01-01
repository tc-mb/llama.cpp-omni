"""Aggregate completed, order-balanced replays. Omit initial weight warmup."""
from pathlib import Path
import csv,statistics as st
p=Path(__file__).resolve().parent/'results'
out=[]
for pp in sorted(p.glob('*_cross.csv')):
    tag=pp.name.split('_')[0]
    if tag.startswith('xdesk'): continue # Use desktop.py for multi-tool cases
    rows=list(csv.DictReader(pp.open()))[1:]
    if not rows: continue
    ref=None
    for mode in sorted({int(row['mode']) for row in rows}):
        subset=[row for row in rows if int(row['mode'])==mode]
        assert all(r['same']=='True' for r in subset)
        case='text' if float(subset[0]['tool_ms'])==0 else 'short'
        names=('span_ms','total_ms','commit_ms','tool_ms')
        ms={n:st.median(float(r[n]) for r in subset) for n in names}
        if mode==0: ref=ms
        assert ref
        out.append(dict(test=tag,case=case,mode=mode,sessions=len(subset),
            **{n:round(ms[n],3) for n in names},
            internal_tok_s=round(48000/ms['span_ms'],3) if case=='text' else '',
            **{n[:-3]+'_reduction_pct':round(100*(1-ms[n]/ref[n]),2) if ref[n] else '' for n in names}))
with (p/'crossover.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,out[0]);w.writeheader();w.writerows(out)
