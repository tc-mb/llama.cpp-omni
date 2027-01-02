"""Validate and compress CPU route statistics from the 3 shadow sessions."""
from pathlib import Path
import json,re
import numpy as np
d=Path(__file__).resolve().parent/'results'
wsl=Path.home()/'minicpm55/perf-hot-v5'
log=(wsl/'obs1.log').read_text(errors='replace').splitlines()
assert not any('[hot-v5]' in t or 'CUDA error' in t for t in log)
prefills=list(map(int,re.findall(r'llm prefill \(fused\).*?tokens=(\d+)', '\n'.join(log))))
bins=np.fromfile(wsl/'obs1.bin','<u2').reshape(-1,27,260)
assert (bins[:,:,0]==0x4856).all() and (bins[:,:,1]==np.arange(27)).all() and (bins[:,:,3]==256).all()
assert (bins[:,:,2]==bins[:,0:1,2]).all() and (bins[:,:,4:].sum(-1)==bins[:,:,2]*8).all()
assert (bins[:,:,4:].max(-1)<=bins[:,:,2]).all()
n=bins[:,0,2]
a=0
out={}
for name in ['desk','green','long']:
    metrics=json.loads((d/f'obs1_{name}.json').read_text())
    end=int((d/f'end_{name}').read_text())
    assert end%bins[0].nbytes==0
    b=end//bins[0].nbytes
    starts=np.where((n[a:b]>=81)&(n[a:b]<=100))[0]+a
    assert len(starts)==metrics['commits']==metrics['config']['seconds'] and not metrics['unfinished']
    assert list(n[starts])==prefills[:len(starts)]
    del prefills[:len(starts)]
    assert max(n[starts[0]:b])<=100
    out[name]=bins[starts[0]:b,:,4:]
    print(name,'prompt',n[a:starts[0]].tolist(),'frames',len(starts),'forwards',len(out[name]),'tokens',n[starts[0]:b].sum())
    a=b
assert a==len(bins) and not prefills
np.savez_compressed(d/'counts.npz',**out)
(d/'profile.log').write_text('\n'.join(t for t in log if '[prof]' in t and ('llm prefill' in t or 'llm decode' in t))+'\n')
