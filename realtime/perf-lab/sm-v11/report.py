import csv, statistics as st
import os
from pathlib import Path
wd=Path(os.getenv('SM11_OUT',Path(__file__).parent/'results'))
def summary(files, keys, modes, out):
    sets={}
    for f in files:
        with f.open() as h:
            rows=list(csv.DictReader(h))
        assert rows and all(int(r['bit_errors'])==0 for r in rows)
        table={(tuple(int(r[k]) for k in keys),int(r['mode'])):float(r['median_us']) for r in rows}
        assert len(table)==len(rows) and len({r['rep'] for r in rows})==1
        if sets: assert table.keys()==next(iter(sets.values())).keys()
        sets[f]=table
    assert len(sets)==6
    with (wd/out).open('w') as fo:
        w=csv.writer(fo,lineterminator='\n')
        w.writerow(keys+['baseline_us']+[name+'_us' for name in modes]+['median_ratio','median_reduction_pct','wins','runs'])
        for key in sorted({k for k,m in table}):
            med=[round(st.median(t[key,j] for t in sets.values()),2) for j in range(len(modes)+1)]
            rr=[t[key,0]/t[key,len(modes)] for t in sets.values()]
            ratio=st.median(rr)
            w.writerow([*key,*med,round(ratio,4),round(100*(1-1/ratio),2),sum(x>1 for x in rr),len(rr)])
summary(sorted(wd.glob('run*.csv')), ['down','ntok','routes','pairs'],['reorder','gate_up','down_only','both'],'kernels.csv')
if len(list(wd.glob('mixed*.csv')))==6:
    summary(sorted(wd.glob('mixed*.csv')), ['down','ntok','hot','reordered'],['candidate'],'transfer.csv')
