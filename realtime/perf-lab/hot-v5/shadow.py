"""Causal trace replay for v5. No model, GPU or live service required."""
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
base=Path(__file__).resolve().parent
d=base/'results'
with open(base/'history/prior.csv') as f:
    rows=list(csv.DictReader(f))
assert all((int(r['layer']),int(r['expert']))==divmod(i,256) for i,r in enumerate(rows))
size=np.array([int(r['bytes']) for r in rows]).reshape(40,256)
prior=np.array([int(r['hits']) for r in rows]).reshape(40,256)
assert np.array_equal(prior,np.load(d/'prior.npy'))
assert (size==size[:,0:1]).all() and size[27:].sum()==6144*2**20
freq=prior[:27]/89552.
unit=size[:27,0]
frames=[]
with np.load(d/'counts.npz',allow_pickle=False) as z:
    for name in ['desk','green','long']:
        data=z[name].astype(np.int32)
        n=data[:,0].sum(axis=-1)//8
        starts=np.flatnonzero(n>=81)
        assert starts[0]==0 and np.all(data.sum(-1)==n[:,None]*8)
        for a,b in zip(starts,np.r_[starts[1:],len(n)]):
            frames.append((name,data[a:b],n[a:b]))
assert len(frames)==58

def initial(drop,scope):
    budget=size[27:27+drop].sum()
    resident=np.zeros_like(freq,dtype=bool)
    if drop and scope=='all27':
        ranked=np.argsort((-freq/unit[:,None]).ravel(),kind='stable')
        sizes=size[:27].ravel()
        for i in ranked:
            if sizes[i]<=budget:
                resident.flat[i]=True
                budget-=sizes[i]
            if budget<min(unit): break
    elif drop:
        targets={'two':[18,20],'four':[14,18,20,21]}[scope]
        for l in targets:
            resident[l,np.argsort(-freq[l],kind='stable')[:256//len(targets)]]=True
    return resident

def rebalance(res,score,cap):
    # Slots are not reallocated across layers: all three matrices have equal size within a layer.
    proposals=[]
    for l in range(27):
        if not res[l].any():continue
        cold=np.flatnonzero(res[l])
        hot=np.flatnonzero(~res[l])
        cold=cold[np.argsort(score[l,cold],kind='stable')]
        hot=hot[np.argsort(-score[l,hot],kind='stable')]
        for i,j in zip(hot,cold):
            gain=score[l,i]-score[l,j]
            if gain<=0: break
            proposals.append((gain/unit[l],l,i,j))
    moved=0
    for gain,l,i,j in sorted(proposals,reverse=True)[:cap]:
        res[l,j]=False
        res[l,i]=True
        moved+=unit[l]
    return moved

def test(drop,scope,cap,kind='combined'):
    res=initial(drop,scope)
    whole=13-drop
    total_bytes=size[27+drop:].sum()+size[:27][res].sum()
    assert total_bytes<=6144*2**20
    score=freq.copy()
    values=defaultdict(float)
    total_swap=0
    for j,(name,data,n) in enumerate(frames):
        hits=(data*res[None,:,:]).sum(axis=-1)
        # Layer 27 (and possibly 28,29) becomes fully CPU. No routing from GPU layers is assumed.
        for k,nt in enumerate(n):
            stage='prefill' if k==0 else ('single' if nt==1 else 'other')
            for s in [stage,'media']+(['tail'] if k>0 else []):
                values[s+'_slots']+=40*8*nt
                values[s+'_hits']+=whole*8*nt+hits[k].sum()
                values[s+'_forwards']+=1
                values[s+'_cpu']+=drop+np.count_nonzero(hits[k]<8*nt)
                values[s+'_both']+=np.count_nonzero((hits[k]>0)&(hits[k]<8*nt))
                if scope=='two': values[s+'_full']+=np.count_nonzero(hits[k,[18,20]]==8*nt)
        if cap and j+1<len(frames):
            # Only completed frames update the scores used by the next frame.
            update=data.sum(axis=0)/n.sum()
            if kind=='balanced' and len(n)>1:
                update=.5*data[0]/n[0]+.5*data[1:].sum(axis=0)/n[1:].sum()
            score=.5*score+.5*update
            total_swap+=rebalance(res,score,cap)
            assert total_bytes==size[27+drop:].sum()+size[:27][res].sum()
    out=dict(whole=whole,scope=scope,limit=cap,history=kind,gpu_experts=int(256*whole+res.sum()),MiB=total_bytes/2**20,
             upload_MiB_per_frame=round(total_swap/len(frames)/2**20,3))
    for s in ['prefill','single','other','tail','media']:
        v=values
        out[s+'_tokens']=int(v[s+'_slots']//320)
        out[s+'_pct']=round(100*v[s+'_hits']/v[s+'_slots'],3)
        out[s+'_cpu_layers']=round(v[s+'_cpu']/v[s+'_forwards'],3)
        out[s+'_both_layers']=round(v[s+'_both']/v[s+'_forwards'],3)
        if s in ('prefill','single'):
            out[s+'_all_hit_two_pct']=round(50*v[s+'_full']/v[s+'_forwards'],3) if scope=='two' else ''
    return out

tests=[test(0,'fixed',0)]
for drop,scope in [(1,'two'),(1,'four'),(1,'all27'),(2,'all27'),(3,'all27')]:
    tests.extend(test(drop,scope,limit) for limit in (0,8,16,10240))
    tests.append(test(drop,scope,8,'balanced'))
with open(d/'shadow.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(tests[0]))
    w.writeheader()
    w.writerows(tests)
for t in tests:
    print(*(t[k] for k in ['whole','scope','limit','history','gpu_experts','upload_MiB_per_frame','prefill_pct','single_pct','tail_pct','media_pct','prefill_cpu_layers','single_cpu_layers','single_all_hit_two_pct']))
