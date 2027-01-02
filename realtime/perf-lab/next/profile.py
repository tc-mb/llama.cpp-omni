"""Offline Nsight comparison against the v4 40-unit run. See README.md."""
import csv,sys
from pathlib import Path
from statistics import mean
from compare import same, read, results, measure, here
import json
sys.path.insert(0,str(here.parent/'live26'))
import gpu

def profile():
    path=Path.home()/'minicpm55/perf-nsys/duplexRT5.sqlite'
    sys.argv=['gpu.py',str(path),'--out',str(results/'cuda'),'--anchors','81']
    original=gpu.classify
    gpu.classify=lambda name,x: ('gdn',name) if name in ('gdn','gdn5::gdn') else original(name,x)
    gpu.main()

def report(folder):
    def load(name):
        with (folder/(name+'.csv')).open() as f:return list(csv.DictReader(f))
    calls=load('calls')
    print(folder,len(calls),'calls',sum(x['tag'].startswith('decode/embd/') for x in calls),'frames')
    for kind in ['decode/tokens/1','decode/embd/84']:
        r=[x for x in calls if x['tag']==kind]
        print(kind,len(r),' '.join(f'{k}={mean(float(a[k]) for a in r):.3f}' for k in (
            'gpu_active_ms','cpu_graph_ms','api_sync_ms','cpu_gpu_overlap_ms','moe_ms','quant_ms','vocab_ms','gdn_ms','until_gpu_end_ms')))
        for x in load('kernels'):
            if x['tag']==kind and x['family'] in ['gdn','vocab']: print(x['kernel'],x['launches'],x['ms_per_call'])
    return [x['tag'] for x in calls]

if __name__=='__main__':
    profile()
    old=here.parent/'live26'/'results'
    tags=report(old/'cuda')
    new=report(results/'cuda')
    print('matched ordered shapes:',tags==new)
    names=['ns_'+t for t in ['short','green','text','desk']]
    for name in names:
        print(name,same(json.loads((old/(name+'.json')).read_text()),read(name)))
    measure(results/'prof.log',['nsPrime']+names,'prof.csv')
