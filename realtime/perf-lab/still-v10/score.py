"""Per-session AV measurements. No tools run on the desktop."""
from pathlib import Path
import json,re,statistics as st,csv,sys,math
p=Path(__file__).resolve().parent/'results'
def median(seq):
    seq=list(seq)
    return round(st.median(seq),2) if seq else ''
def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def score(tag):
    path=p/(tag+'.log')
    data=[]
    if path.exists():
        logs=path.read_text().splitlines()
    else:
        logs=(Path.home()/'minicpm55/perf-still-v10'/(tag+'.log')).read_text(errors='replace').splitlines()
    text='\n'.join(logs)
    assert 'CUDA error' not in text
    actions=re.findall(r'\[still\] index=(\d+) mode=(\d+) action=(\w+) vision=(\d+) audio=(\d+) slices=(\d+) ok=(\d+)',text)
    enc=re.findall(r'\[prof\] encoder index=(\d+) VPM=([\d.]+)ms APM=([\d.]+)ms wall=([\d.]+)ms',text)
    pf=re.findall(r'\[prof\] llm prefill \(fused\).*?tokens=(\d+) ms=([\d.]+)',text)
    sp=re.findall(r'\[prof\] llm decode \(fc spoken\).*?ms=([\d.]+)',text)
    ns=re.findall(r'\[prof\] llm decode \(fc non-spoken\).*?ms=([\d.]+)',text)
    rows=[];summary=[]
    parts=list(csv.DictReader((p/(tag+'.index')).open()))
    pos=0
    for part in parts:
        case,mode=part['case'],part['mode']
        def get(filename):return json.loads(filename.read_text(encoding='utf-8-sig'))
        d=get(p/(tag+'_'+case+'.'+mode+'.json'))
        ref=p/(tag+'_'+case+'.off.json')
        for alternative in sys.argv[1:]:
            if not ref.exists():ref=p/(alternative+'_'+case+'.off.json')
        baseline=get(ref) if ref.exists() else None
        n=d['commits']
        assert n==d['config']['seconds']==len(d['unit_metrics']) and not d['unfinished']
        def tool_sig(z):return [(v['unit'],v['call']) for v in z['calls']]
        eq=lambda k:d[k]==baseline[k] if baseline else ''
        tools={j:t for k,j,t in d['timing'] if k=='response.tool_call.done'}
        s=[]
        for i in range(n):
            j=pos+i
            idx,m,a,vis,aud,sl,ok=actions[j]
            ii,vpm,apm,wall=enc[j]
            pt,pms=pf[j]
            assert ok=='1' and idx==ii and int(m)==['off','cache','skip','guard'].index(mode)
            assert int(aud)>0 and not d['unit_metrics'][i].get('n_tts_tokens')
            assert (int(vis)==0)==(a=='skip')
            if i==0 or case=='desk' or (case=='green' and i==7):assert a in ('new','bypass')
            s.append(dict(tag=tag,case=case,mode=mode,unit=i,action=a,vision=int(vis),audio=int(aud),
                vpm_ms=float(vpm),apm_ms=float(apm),encoder_ms=float(wall),prefill_tokens=int(pt),prefill_ms=float(pms),
                decode_ms=round(float(sp[j])+float(ns[j]),3),tool_ms=tools.get(i,''),commit_ms=d['commit_latency_ms'][i],
                kv=d['kv'][i]))
        rows+=s
        pos+=n
        same=[r for r in s if r['unit']!=0 and not (case=='green' and r['unit']==7) and case!='desk']
        vals=sorted(x['commit_ms'] for x in s)
        sm=dict(tag=tag,case=case,mode=mode,n=n,new=sum(r['action'] in ('new','bypass') for r in s),
            skip=sum(r['action']=='skip' for r in s),guard=sum(r['action'] in ('active','tail') for r in s),cache=sum(r['action']=='cache' for r in s),refresh=sum(r['action']=='refresh' for r in s),
            p50=median(vals),p95=vals[math.ceil(.95*n)-1],over=sum(v>1000 for v in vals),
            tokens=sum(r['prefill_tokens'] for r in s),last_kv=s[-1]['kv'],calls=len(d['calls']),
            tool_frames=' '.join(map(str,tools)),tool_ms=median(tools.values()),same_calls=tool_sig(d)==tool_sig(baseline) if baseline else '',
            output_equal=eq('output_digest'),order_equal=eq('order'),kv_equal=eq('kv'))
        for name in ['encoder_ms','prefill_tokens','prefill_ms','commit_ms']:
            sm['repeat_'+name]=median(x[name] for x in same)
        summary.append(sm)
        print(case,mode,sm['skip'],sm['p50'],sm['repeat_prefill_ms'],sm['tool_ms'],sm['same_calls'],sm['output_equal'],sm['kv_equal'])
    if path.exists():assert len(actions)==len(enc)==len(pf)==len(sp)==len(ns)==pos
    write(p/(tag+'_frames.csv'),rows);write(p/(tag+'_summary.csv'),summary)
for tag in sys.argv[1:]:score(tag)
