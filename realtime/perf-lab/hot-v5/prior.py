"""Produce a frozen prior from the first 100 historical unpruned tasks only."""
from pathlib import Path
import sys, json
import numpy as np
base=Path(__file__).resolve().parent
routes=Path(sys.argv[1])
hist=np.zeros((40,256),np.int64)
steps=0
for i in range(100):
    f=routes/f"F{i:03}.npz"
    first=next(e['batch_observed'] for e in map(json.loads,f.with_suffix('.jsonl').read_text().splitlines()) if e['type']=='response.unit.started')
    with np.load(f,allow_pickle=False) as z:
        b=z["batch"];start=np.searchsorted(b,first)
        assert start==944
        v=z["expert"][start:]
        assert v.shape[1:]==(40,8)
        steps+=len(v)
        hist+=np.bincount((v+np.arange(40)[None,:,None]*256).ravel(),minlength=10240).reshape(40,256)
assert np.all(hist.sum(1)==steps*8)
np.save(base/'results/prior.npy',hist)
print(steps,hist.sum())
