from statistics import median
from csv import DictReader
from pathlib import Path
def read(p,l,v):
    with open(p) as f:
        row,=(x for x in DictReader(f) if x['n']=='1' and x['mask']=='0' and int(x['variant'])==v and int(x['layer'])==l)
        return [float(row['p50_us']), float(row['p95_us'])]
print('runs,layer,old_median_us,new_median_us,old_p95_us,new_p95_us,median_reduction_pct')
for test in ['uncached','paired']:
    files=sorted(Path('.').glob(test+'*.csv'))
    for l in [0,5]:
        a,b=[[read(p,l,v) for p in files] for v in [0,1]]
        old,p=map(median,zip(*a))
        new,q=map(median,zip(*b))
        print(test,l,old,new,p,q,round(100*(1-new/old),2),sep=',')
