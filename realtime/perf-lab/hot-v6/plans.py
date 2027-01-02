"""Static seed layouts for the unpruned full-v5 experiment. No live service operations."""
import csv, numpy as np
from pathlib import Path
base=Path(__file__).resolve().parent
out=Path.home()/'minicpm55/perf-hot-v6'
out.mkdir(exist_ok=True)
rows=list(csv.DictReader(open(base.parent/'hot-v5/history/prior.csv')))
assert all(divmod(i,256)==(int(r['layer']),int(r['expert'])) for i,r in enumerate(rows))
size=np.array([int(x['bytes']) for x in rows]).reshape(40,256)
hits=np.array([int(x['hits']) for x in rows]).reshape(40,256)
assert np.array_equal(hits,np.load(base.parent/'hot-v5/results/prior.npy'))
assert size[27:].sum()==6144*2**20
for name,drop,scope in [('one',1,None),('two',2,None),('three',3,None),('five',5,None),('seven',7,None),('narrow',1,[18,20]),('four',1,[14,18,20,21]),('mid',2,[5,6,8,9,11,12,14,15]),('tiny',0,[])]:
    remaining=int(size[27:27+drop].sum())
    slot=np.full_like(hits,-1)
    if scope is None:
        for idx in np.argsort((-hits[:27]/size[:27]).ravel(),kind='stable'):
            layer,expert=divmod(idx,256)
            if size[layer,expert]<=remaining:
                slot[layer,expert]=np.count_nonzero(slot[layer]>=0)
                remaining-=int(size[layer,expert])
            if remaining<int(size.min()):break
    elif scope:
        per=remaining//sum(int(size[i,0]) for i in scope)
        for layer in scope:
            slot[layer,np.argsort(-hits[layer],kind='stable')[:per]]=np.arange(per)
    print(name,27+drop,int((slot>=0).sum()),int(size[slot>=0].sum())/2**20)
    with open(out/(name+'.tsv'),'w') as f:
        for l in range(27):
            for e in range(256):
                print(l,e,size[l,e],slot[l,e],hits[l,e],file=f)
