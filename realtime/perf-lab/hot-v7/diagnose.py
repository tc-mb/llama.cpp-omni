"""On/off comparison from frame-alternating runs. CUDA events are restricted to AV prefill."""
import re,csv,sys,statistics as st
from pathlib import Path
d=Path(__file__).resolve().parent/'results'
tag=sys.argv[1]
raw=(d/f'{tag}.log').read_text()
def lines(k):
    return [{a:float(b) for a,b in re.findall(r'(\w+)=([\d.]+)',s)} for s in raw.splitlines() if '['+k+'] frame=' in s]
r=lines('hot7'); h=lines('hot6')
pf=[float(x) for x in re.findall(r'llm prefill \(fused\).*?tokens=\d+ ms=([\d.]+)',raw)]
assert len(r)==len(h)==len(pf)
out=[]
for j,(a,b,ms) in enumerate(zip(r,h,pf)):
    assert a['frame']==b['frame']==j+1
    assert a['raw']-a['sent']==8192*a['folded']
    out.append(dict(frame=j+1,pack=int(a['folded']>0),raw=a['raw']/2**20,sent=a['sent']/2**20,pf=ms,**{k:a[k] for k in ['input_ms','kernel_ms','pack_ms','return_ms']},work=a['work_us']/1000,reduce=a['reduce_us']/1000,wait=b['wait_us']/1000))
with (d/f'{tag}_events.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,list(out[0]));w.writeheader();w.writerows(out)
for sel in [0,1]:
    members=[x for x in out if x['pack']==sel]
    if members:
        print(len(members),'pack',sel,'reduction %',round(100*(1-sum(x['sent'] for x in members)/sum(x['raw'] for x in members)),2),{k:round(st.median(x[k] for x in members),3) for k in list(out[0])[2:]})
