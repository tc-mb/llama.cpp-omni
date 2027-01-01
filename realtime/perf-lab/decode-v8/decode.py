"""Decode cost per submitted unit. Steps include protocol or hidden symbols."""
from pathlib import Path
import csv,sys,json,re,statistics as st
root=Path(__file__).resolve().parent/'results'
def median(seq):
    a=list(seq)
    return round(st.median(a),3) if a else ''
def export(file,rows):
    with (root/file).open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
rows=list(csv.DictReader((root/'frames.csv').open()))
totals=[];traces=[];tools=[]
for tag in sys.argv[1:]:
    s=(root/(tag+'.log')).read_text()
    ff=[x for x in rows if x['name']==tag]
    for case in ['desk','long','green','short']:
        d=json.loads((root/f"{tag}_{case}.json").read_text(encoding="utf-8-sig"))
        begins=[(i,ms) for k,i,ms in d['timing'] if k=='response.tool_call.begin']
        ends=[(i,ms) for k,i,ms in d['timing'] if k=='response.tool_call.done']
        assert len(begins)==len(ends)
        for (i,a),(j,b) in zip(begins,ends):
            tools.append(dict(name=tag,case=case,start_unit=i,done_unit=j,begin_ms=a,done_ms=b,elapsed_ms=round(b-a+(j-i)*1000+d["send_late_ms"][j]-d["send_late_ms"][i],2)))
    for x in ff:x['decode']=float(x['spoken_ms'])+float(x['nonspoken_ms'])
    t=0;stats=[]
    for line in s.splitlines():
        m=re.search(r'\[CPM graph\] size=(\d+) limit=(\d+) calls=(\d+) capture=(\d+) replay=(\d+)',line)
        if m:
            size,limit,n,cap,replay=map(int,m.groups())
            if n<=t:stats.append(prev)
            prev=n,cap,replay;t=n
    if t:stats.append(prev)
    saves=[float(x) for x in re.findall(r'save_ms=([\d.]+)',s)]
    traces.append(dict(tag=tag,graph_calls=sum(x[0] for x in stats),captures=sum(x[1] for x in stats),replays=sum(x[2] for x in stats),groups=len(saves),
        full=s.count('[wire] match'),miss=s.count('[wire] mismatch'),save_ms=median(saves),single_hit=s.count('[cpu8] single=')))
    for name in ('desktop','listen','tool','green-think','green-act','short-act','text45','text-rest','all'):
        def match(x):
            desk=x['case'] in ['desk','long']
            return {'desktop':desk,'listen':desk and float(x['steps'])==1 and not x['tool'],
                    'tool':desk and bool(x['tool']),'green-think':x['case']=='green' and x['unit']=='3',
                    'green-act':x['case']=='green' and x['unit']=='7','short-act':x['case']=='short' and x['unit']=='1',
                    'text45':x['case']=='text' and x['unit']=='0','text-rest':x['case']=='text' and x['unit']=='1','all':True}[name]
        data=[x for x in ff if match(x)]
        if not data:continue
        keys=['decode','spoken_ms','nonspoken_ms','pf','ms','tool']
        totals.append(dict(name=tag,group=name,n=len(data),**{k:median(float(x[k]) for x in data if x[k]!='') for k in keys},
                   sum_decode=round(sum(x['decode'] for x in data),2),over=sum(float(x['ms'])>1000 for x in data)))
export('tools.csv',tools);export('decode.csv',totals);export('trace.csv',traces)
