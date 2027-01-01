"""Rebuild frame measurements using only saved, ordered results and [prof] lines."""
import csv, json, re, sys
from pathlib import Path
from statistics import median,mean
here=Path(__file__).resolve().parent
results=here/'results'
def read(name):
    return json.loads((results/(name+'.json')).read_text())
def same(a,b):
    for field in ['order','kv','metric_indices','output_digest','output','unfinished']:
        if a[field]!=b[field]: return field
    return 'equal'
def parse(log):
    sections={k:[] for k in ['av','pf','sp','ns']}
    for line in log.read_text(errors='replace').splitlines():
        if '[prof]' not in line: continue
        if 'encoder index=' in line: sections['av'].append(float(re.search(r'wall=([\d.]+)',line)[1]))
        for label,k in [('llm prefill (fused)','pf'),('llm decode (fc spoken)','sp'),('llm decode (fc non-spoken)','ns')]:
            if label in line:
                m=re.search(r'tokens=(\d+) ms=([\d.]+)',line)
                sections[k].append((int(m[1]),float(m[2])))
    return sections
def measure(log,names,dest,partial=False):
    sections=parse(log)
    frames=[]
    i=0
    for name in names:
        d=read(name)
        for j,lat in enumerate(d['commit_latency_ms']):
            av=sections["av"][i]
            pf,sp,ns=(sections[x][i] for x in ['pf','sp','ns'])
            if d.get('unit_metrics'): assert ns[0]==d['unit_metrics'][j]['non_spoken_steps']+2 or ns[0]==d['unit_metrics'][j]['non_spoken_steps']+3,(name,j,ns)
            call=[a for event,k,a in d['timing'] if event=='response.tool_call.done' and k==j]
            frames.append(dict(run=name,unit=j,kv=d['kv'][j],av=av,pf_tokens=pf[0],pf=pf[1],sp_tokens=sp[0],sp=sp[1],ns_tokens=ns[0],ns=ns[1],llm=round(pf[1]+sp[1]+ns[1],2),commit=lat,tool_ms=','.join(map(str,call))))
            i+=1
    if not partial: assert set(map(len,sections.values()))=={i},(i,{k:len(v) for k,v in sections.items()})
    if dest:
        with (results/dest).open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=frames[0].keys())
            w.writeheader();w.writerows(frames)
    return frames
def show(rows,names,units=None):
    sub=[r for r in rows if r['run'] in names and (units==None or r['unit'] in units)]
    print(' '.join(names),len(sub),' '.join(f"{k}={median(r[k] for r in sub):.2f}" for k in ('av','pf','sp','ns','llm','commit')), 'tools',[r['tool_ms'] for r in sub if r['tool_ms']])
combo=['prime']+['combo'+str(i) for i in range(8)]
if __name__=='__main__':
    r=measure(Path(sys.argv[1]),combo,None,True)
    for ix in [[0,3,5,6],[1,2,4,7]]:
        n=['combo'+str(i) for i in ix]
        assert all(same(read(nm),read('combo0'))=='equal' for nm in n)
        for u in [[0],[1],[2],range(3,8),None]: show(r,n,u)


trial=['warm','textA','pack','tail','blank','ctrl','cpu','gridT','dragT','countT']+['ctrlAB'+str(i) for i in range(4)]+['gridC','dragC','countC']
focus=combo+['gridB','dragB','countB','short0','short1','green1','green0','desk0','desk1']
def export():
    for label,names in [('trial',trial),('focus',focus)]:
        rows=measure(results/(label+'.log'),names,label+'.csv')
    for case in ['green','short','desk']:
        assert same(read(case+'0'),read(case+'1'))=='equal'
        for i in [0,1]: show(rows,[case+str(i)])
    for case in ['Grid','Drag','Count']:
        ref=json.loads((here.parent/'duplex'/'results'/('v4_'+case+'Text.json')).read_text())
        for tag in ['T','C','B']:
            name=case.lower()+tag
            diff=same(read(name),ref)
            if tag!='T': assert diff=='equal',name
            print(name,diff)
