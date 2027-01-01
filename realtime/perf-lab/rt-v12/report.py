"""Read back per-unit data from the private backend and the Windows client."""
from pathlib import Path
import re,csv,json,statistics as s,sys,math
root=Path(__file__).resolve().parent/'results'
def write(name,data):
    with (root/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,data[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(data)
def md(values):
    seq=list(values)
    return round(s.median(seq),3) if seq else ''
def calls(d):
    return [(c['unit'],c['call']) for c in d['calls']]
def parse(tag):
    wd=root/tag
    mode=(wd/'mode').read_text()
    text=(wd/'backend.log').read_text(errors='replace')
    maps=(wd/'maps').read_text()
    assert not re.search('CUDA error|out of memory|numerical error|context_full',text,re.I)
    if mode not in ('base','gdn'):
        assert 'perf-rt-v12/libomni.so' in maps and 'perf-decode-v8/cpu' in maps
        assert '[cpu8]' in text and 'eligible=1 view=1' in text and 'perf-sm-v11/gdn' in maps
    acts=re.findall(r'\[still\] index=(\d+) mode=(\d+) action=(\w+) vision=(\d+) audio=(\d+) slices=(\d+) ok=(\d+)',text)
    pfs=re.findall(r'prefill \(fused\) n_past=(\d+)->\d+ pos=\+\d+ tokens=(\d+) ms=([\d.]+)',text)
    spo=re.findall(r'decode \(fc spoken\).*?tokens=(\d+) ms=([\d.]+)',text)
    ns=re.findall(r'decode \(fc non-spoken\).*?tokens=(\d+) ms=([\d.]+) steps=(\d+)',text)
    enc=re.findall(r'encoder index=(\d+) VPM=([\d.]+)ms APM=([\d.]+)ms wall=([\d.]+)ms',text)
    hot=re.findall(r'\[hot6\] frame=(\d+) pf=(\d+)/(\d+).*?wait_us=([\d.]+).*?published=(\d+)',text)
    work=re.findall(r'\[hot7\] frame=\d+ raw=(\d+) sent=(\d+) folded=\d+ work_us=([\d.]+) reduce_us=([\d.]+)',text)
    assert len(acts)==len(pfs)==len(spo)==len(ns)==len(enc)==len(hot)==len(work),[len(z) for z in (acts,pfs,spo,ns,enc,hot,work)]
    if mode in ('auto','low','release'):
        assert 'perf-rt-v12/libhot_v6.so' in maps
        selection=re.search(r'init_free_mib=([0-9.]+) requested_reserve_mib=([0-9.]+) slots=(\d+) plan_mib=([0-9.]+)',text)
        assert selection
        slots=int(selection[3])
        assert 522<=slots<=797
        if slots>522: assert float(selection[1])-float(selection[4])+0.2>=float(selection[2])
        if mode=='low':assert slots==522
    else:slots=797 if mode=='wide' else 522
    rows=[];checks=[]
    free=min(float(v[5]) for v in csv.reader((wd/'gpu.csv').open()) if len(v)==9)
    for f in sorted(wd.glob('??-*.json')):
        v=json.loads(f.read_text())
        case=v['config']['case'];idx=int(f.name[:2]);n=v['commits']
        ref=root/'a1'/f.name
        if case=='desk' and idx==6:ref=root/'a1'/'01-desk.json'
        if not ref.exists():ref=root.parent.parent/'still-v10/results'/('av2_'+case+'.guard.json')
        orig=json.loads(ref.read_text('utf-8-sig'))
        for h in ('media_hash','policy_hash'):
            if h in orig['config']:assert v['config'][h]==orig['config'][h],(h,tag,f)
        assert not v['unfinished'] and len(v['unit_metrics'])==n==v['config']['seconds']
        eq=lambda k:v[k]==orig[k]
        times={j:dt for what,j,dt in v['timing'] if what=='response.tool_call.done'}
        z=v['summary']
        assert not z['executed'] and z['valid_calls']==len(v['calls'])
        if case=='green': assert z['green_hit']
        if case=='red':assert z['no_false_trigger']
        if case=='short':assert z['inside_button_bbox']==[True]
        if case=='text':assert not calls(v)
        checks.append(dict(tag=tag,mode=mode,idx=idx,case=case,init_s=v['init_s'],commits=n,
            valid=z['valid_calls'],same_output=eq('output_digest'),same_calls=calls(v)==calls(orig),same_order=eq('order'),same_kv=eq('kv'),
            slots=slots,min_free=free,send_late_max_ms=max(v['send_late_ms']),button=z.get('inside_button_bbox',''),green=z.get('green_hit',''),red=z.get('no_false_trigger','')))
        for i in range(n):
            j=len(rows)
            ind,m,action,vision,audio,_,ok=acts[j]
            assert m=='3' and ok=='1' and int(audio)>0 and ind==enc[j][0]
            assert not v['unit_metrics'][i].get('n_tts_tokens') and (int(vision)==0)==(action=='skip')
            if not i or case=='desk' or (case=='green' and i==7):assert action=='new'
            past,num,pf=pfs[j];step,sp=spo[j];num_ns,nsms,steps=ns[j]
            count,total,wait,published=hot[j][1:]
            d=dict(tag=tag,mode=mode,idx=idx,case=case,i=i,action=action,audio=int(audio),vision=int(vision),
                past=int(past),tokens=int(num),encode=float(enc[j][3]),pf=float(pf),spoken=float(sp),ns=float(nsms),steps=int(steps),
                decode=round(float(sp)+float(nsms),3),queue=v['unit_metrics'][i]['queue_wait_ms'],
                commit=v['commit_latency_ms'][i],tool_ms=times.get(i,''),hot_pct=round(100*int(count)/int(total),2),
                wait=round(float(wait)/1e3,4),published=int(published),mib=round(int(work[j][1])/2**20,2),cpu_overlap=round(float(work[j][2])/1e3,3))
            rows.append(d)
    assert len(rows)==len(acts) and rows
    return rows,checks
def stats(data):
    x=lambda k:[d[k] for d in data if d[k]!='']
    return dict(tag=data[0]['tag'],case=data[0]['case'],n=len(data),p50=md(x('commit')),p95=sorted(x('commit'))[math.ceil(len(data)*.95)-1],
        over=sum(z>1000 for z in x('commit')),pf=md(x('pf')),decode=md(x('decode')),tool=md(x('tool_ms')),total_decode=round(sum(x('decode')),2),
        hot_pct=md(x('hot_pct')),wait=md(x('wait')),cpu_overlap=md(x('cpu_overlap')),mib=md(x('mib')))
if __name__=='__main__':
    frames=[];checks=[];summary=[]
    for tag in sys.argv[1:]:
        rows,check=parse(tag)
        frames+=rows;checks+=check
        for case in dict.fromkeys(d['case'] for d in rows):summary.append(stats([d for d in rows if d['case']==case]))
    write('frames',frames);write('checks',checks);write('summary',summary)
    print((root/'summary.csv').read_text())
    print('mismatch',[(v['tag'],v['case'],k) for v in checks for k in v if k.startswith('same_') and not v[k]])
