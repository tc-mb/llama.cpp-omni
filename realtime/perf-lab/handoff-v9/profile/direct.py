"""Separate CUDA kernels that access host memory from explicit CE transfers."""
from pathlib import Path
import csv,sqlite3,statistics as st
base=Path(__file__).resolve().parent/'handV9b'
tokens=list(csv.DictReader((base/'tokens.csv').open()))
db=sqlite3.connect((Path.home()/'minicpm55/perf-nsys/handV9b.sqlite').as_uri()+'?mode=ro&immutable=1',uri=True)
sql="""SELECT (r.globalTid & 16777215),r.start,s.value,k.end-k.start
FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId=k.correlationId
AND (k.globalPid>>24)=(r.globalTid>>24)
WHERE s.value IN ('upload','download','pack') AND k.deviceId=0"""
events=list(db.execute(sql))
data=[]
for token in tokens:
    a=int(token['start_ns'])
    b=a+round(float(token['host_ms'])*1e6)
    r=dict(token=token['token'])
    for key,n in [('upload',27),('download',27),('pack',2)]:
        values=[d for t,start,k,d in events if t==int(token['thread']) and a<=start<b and key==k]
        assert len(values)==n,(r,key,len(values))
        r[key+'_count']=len(values)
        r[key+'_ms']=sum(values)/1e6
    data.append(r)
with (base/'mapped.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,data[0]);w.writeheader();w.writerows(data)
print(len(data),{k:round(st.mean(r[k] for r in data),6) for k in data[0] if k!='token'})
