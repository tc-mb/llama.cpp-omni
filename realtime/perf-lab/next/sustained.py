"""Compare two 30 s Desktop replays and a 16 s simulated tool return."""
from compare import *
from math import ceil
from verify_live import labels
from pathlib import Path

def latency(v):
    t=sorted(v)
    return tuple(round(x,2) for x in (median(t),t[ceil(len(t)*.95)-1],t[-1]))
def summarize(group):
    times=[k for v in group for k in v['commit_latency_ms']]
    at=[t for v in group for e,_,t in v['timing'] if e=='response.tool_call.done']
    print('n',len(times),'p50/p95/max',latency(times),'exceeded',sum(t>1000 for t in times),
          'tools',len(at),'p50/p95/max',latency(at))
def verify():
    scenarios=['Long','Again','Reply']
    a=[]; b=[]
    for name in scenarios:
        ref=json.loads((here.parent/'duplex/results'/('v4_'+name+'.json')).read_text())
        d=read('live_'+name)
        assert ref['config']==d['config'] and same(ref,d)=='equal' and not d['unfinished'],name
        print(name,'init',d['init_s'],'send lateness max',max(d['send_late_ms']),'results',sum(x[0]=='result' for x in d['order']))
        summarize([d])
        a.append(ref);b.append(d)
    print('v4, no replies'); summarize(a[:2])
    print('v5, no replies'); summarize(b[:2])
    print('v5, with simulated replies'); summarize(b[2:])
    if len(sys.argv)>1:
        off=sum(read('live_'+x)['commits'] for x in labels)*4
        count=sum(v['commits'] for v in b)*4
        with Path(sys.argv[1]).open() as h: lines=[s for s in h if '[prof]' in s][off:off+count]
        assert len(lines)==count
        (results/'sustained.log').write_text(''.join(lines))
    measure(results/'sustained.log',['live_'+x for x in scenarios],'sustained.csv')
if __name__=='__main__':verify()
