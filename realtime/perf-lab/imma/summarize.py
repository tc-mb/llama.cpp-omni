"""Aggregate three independent process runs. All timings are in microseconds."""
import csv
from pathlib import Path
from statistics import median

path=Path(__file__).resolve().parent
def rows(names,keys):
    sets=[]
    for name in names:
        with (path/name).open() as f:
            sets.append({tuple(row[k] for k in keys):row for row in csv.DictReader(f)})
    assert len(sets)==3 and all(s.keys()==sets[0].keys() for s in sets)
    for key in sets[0]:
        yield key, [s[key] for s in sets]

def med(batch,k):
    return median(float(x[k]) for x in batch)

with (path/'summary.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['tensor','tokens','pool','baseline','candidate','baseline_us','candidate_us','median_speedup','rel_l2'])
    refs={}
    for (name,n,pool,mode),batch in rows(['test.csv','test2.csv','test3.csv'],['tensor','tokens','expert_pool','mode']):
        if mode.startswith('v2'):
            refs[name,n,pool]=batch
        else:
            ref=refs[name,n,pool]
            ratio=median(float(a['median_us'])/float(b['median_us']) for a,b in zip(ref,batch))
            writer.writerow([name,n,pool,ref[0]['mode'],mode,med(ref,'median_us'),med(batch,'median_us'),round(ratio,3),med(batch,'rel_l2')])
    for (name,n),batch in rows(['dense1.csv','dense2.csv','dense3.csv'],['tensor','tokens']):
        ratio=median(float(a['mmvq_us'])/float(a['mmq_us']) for a in batch)
        writer.writerow([name,n,'','mmvq','mmq',med(batch,'mmvq_us'),med(batch,'mmq_us'),round(ratio,3),med(batch,'rel_l2')])
