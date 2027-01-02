"""Compute per-case timings and observed hot slot coverage from stored replays."""
from pathlib import Path
import statistics as st
from math import ceil
import csv,json,re,sys
base=Path(__file__).resolve().parent
d=base/'results'
def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))
def pct(l,p=.95):return sorted(l)[ceil(len(l)*p)-1]
def med(x):return round(st.median(x),3)
def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def analyze(name):
    log=(d/(name+'.log')).read_text()
    pfs=[float(x) for x in re.findall(r'llm prefill \(fused\).*?tokens=\d+ ms=([\d.]+)',log)]
    counts=[int(x) for x in re.findall(r'llm prefill \(fused\).*?tokens=(\d+)',log)]
    enc=[float(x) for x in re.findall(r'\[prof\] encoder .*?wall=([\d.]+)ms',log)]
    spoken=[float(x) for x in re.findall(r'llm decode \(fc spoken\).*? ms=([\d.]+)',log)]
    tail=re.findall(r'llm decode \(fc non-spoken\).*? ms=([\d.]+) steps=(\d+)',log)
    assert len(enc)==len(spoken)==len(tail)==len(pfs)
    stats=[dict(re.findall(r'(\w+)=([\d./]+)',s)) for s in log.splitlines() if '[hot6] frame=' in s]
    if stats:assert len(stats)==len(pfs)
    packed=[dict(re.findall(r'(\w+)=([\d.]+)',s)) for s in log.splitlines() if '[hot7] frame=' in s]
    if packed:assert len(packed)==len(pfs)

    with (d/(name+'.csv')).open() as f:
        gpu=list(csv.reader(f,skipinitialspace=True))
    summary=[];events=[];cursor=0
    cases=['desk','green','long','short','text']
    for sample in cases:
        path=d/f'{name}_{sample}.json'
        if not path.exists():continue
        r=read(path);ref=d/f'base1_{sample}.json'
        b=read(ref if ref.exists() else base.parent/'hot-v6/results'/f'mix2_{sample}.json')
        n=r['commits']
        assert not r['unfinished'] and n==r['config']['seconds']==len(r['commit_latency_ms'])
        assert r['config']==b['config'] and all(m.get("n_tts_tokens",0)==0 for m in r.get('unit_metrics',[]))
        tool={i:ms for k,i,ms in r['timing'] if k=='response.tool_call.done'}
        eq=(r['output_digest']==b['output_digest'] and r['order']==b['order'] and r['kv']==b['kv'])
        for i,x in enumerate(r['commit_latency_ms']):
            j=cursor+i
            events.append(dict(name=name,case=sample,unit=i,ms=x,tool=tool.get(i,''),pf=pfs[j],tokens=counts[j],match=eq,
                encoder_ms=enc[j],spoken_ms=spoken[j],nonspoken_ms=float(tail[j][0]),steps=int(tail[j][1]),
                wait_ms=float(stats[j]['wait_us'])/1000 if stats else '',
                reduce_ms=float(packed[j]['reduce_us'])/1000 if packed else '',
                work_ms=float(packed[j]['work_us'])/1000 if packed else ''))
        cursor+=n
    assert cursor==len(pfs),(cursor,len(pfs))
    for sample in cases+['Desktop','AV58','All']:
        sel=[i for i,x in enumerate(events) if sample=='All' or x['case']==sample or (sample=='Desktop' and x['case'] in ['desk','long']) or (sample=='AV58' and x['case'] in ['desk','green','long'])]
        if not sel: continue
        ev=[events[i] for i in sel]
        s=[stats[i] for i in sel] if stats else []
        l=[x['ms'] for x in ev];calls=[x['tool'] for x in ev if x['tool']!='']
        def ratio(field):
            if not s:return 32.5 if name.startswith("base") else ''
            part=[list(map(int,x[field].split('/'))) for x in s]
            if not sum(p[1] for p in part):return ''
            ncpu=int(re.search(r'-ncmoe (\d+)',log)[1])
            # All 27 measured layers must have been included in the plan.
            if field=='pf' and sum(p[1] for p in part)!=sum(x['tokens'] for x in ev)*8*27:return ''
            return round((40-ncpu+27*sum(p[0] for p in part)/sum(p[1] for p in part))*2.5,3)
        row=dict(name=name,case=sample,n=len(ev),same=all(x['match'] for x in ev),
                 p50=med(l),p95=pct(l),max=max(l),over=sum(v>1000 for v in l),
                 prefill=med([x['pf'] for x in ev]),tool_med=med(calls) if calls else '',tools=len(calls),
                 gpu_pf_pct=ratio('pf'),gpu_tail_pct=ratio('tail'),
                 MiB=round(st.mean(float(x['H2D']) for x in s),3) if s else 0,
                 wait_ms=med([float(x['wait_us'])/1e3 for x in s]) if s else 0,
                 close_ms=med([float(x['close_us'])/1e3 for x in s]) if s else 0,
                 hot_result_d2h_MiB=round(st.mean((int(x['pf'].split('/')[0])+int(x['tail'].split('/')[0]))/128 for x in s),3) if s else 0,
                 min_free=min(int(x[5]) for x in gpu))
        actual=[packed[i] for i in sel] if packed else []
        before=row.pop('hot_result_d2h_MiB')
        if not actual:
            row.update(raw_MiB=before,sent_MiB=before,save_pct=0)
        else:
            raw=sum(int(x["raw"]) for x in actual)
            sent=sum(int(x["sent"]) for x in actual)
            assert abs(raw/len(sel)/2**20-before)<.001
            assert all(int(x['raw'])-int(x['sent'])==int(x['folded'])*8192 for x in actual)
            row.update(raw_MiB=before,sent_MiB=round(sent/len(sel)/2**20,3),save_pct=round(100*(raw-sent)/raw,2))
        summary.append(row)
        print(*(row[k] for k in ('name','case','n','same','p50','p95','max','over','prefill','tool_med','gpu_pf_pct','gpu_tail_pct','MiB','wait_ms','close_ms','min_free')))
    return summary,events
if __name__=='__main__':
    s=[];e=[]
    for n in sys.argv[1:]:
        a,b=analyze(n);s+=a;e+=b
    write(d/'compare.csv',s)
    write(d/'frames.csv',e)
