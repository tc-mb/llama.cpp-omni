"""Construct one feasible assignment with measured v5 layer histograms."""
from pathlib import Path
import numpy as np
root=Path.home()/'minicpm55'
out=root/'perf-hot-v7/cpu'
slot=np.loadtxt(root/'perf-hot-v6/two.tsv',dtype=int)[:,3].reshape(27,256)
with np.load(Path(__file__).resolve().parent/'../../hot-v5/results/counts.npz') as z:
    raw=z['long'].astype(int)
a=raw[raw[:,0].sum(axis=-1)==84*8]
rng=np.random.default_rng(20)
for j in [0,5]:
    x=a[len(a)//2,j].copy()
    rows=[]
    for i in range(84):
        sel=np.argsort(-x,kind='stable')[:8]
        assert x[sel].min()>0
        x[sel]-=1
        rng.shuffle(sel)
        rows.append(sel)
    assert not x.any()
    rng.shuffle(rows)
    ids=np.asarray(rows,dtype=np.int32)
    mask=np.where(slot[j,ids]<0,ids,-1).astype(np.int32)
    np.stack([ids,mask]).tofile(out/f'ids{j}.bin')
    print(j,len(np.unique(ids)),(mask<0).sum())
