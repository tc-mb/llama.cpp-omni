"""Order-balanced short alternate tests in the same process, CPU fusion on."""
from pathlib import Path
import re,sys,csv,json,statistics as st
tag=sys.argv[1]
d=Path(__file__).resolve().parent/'results'
s=(d/(tag+'.log')).read_text()
parts=re.split(r'\[rt8\] bits=([03]) unit=0\n',s)[1:][12:]
ref=json.loads((d/'base1_short.json').read_text())
rows=[]
for j,spec in enumerate('A0 B3 C3 D0 E3 F0 G0 H3'.split()):
    bits,log=parts[2*j:2*j+2];assert int(bits)==int(spec[1])
    v=json.loads((d/f'{tag}_short{spec}.json').read_text())
    ns=re.findall(r'llm decode \(fc non-spoken\).*?ms=([\d.]+) steps=(\d+)',log)
    assert len(ns)==v['commits']==4
    # The next slot's first spoken projection may be logged after the previous
    # slot's last non-spoken row. Derive timings only from the current four.
    tool,=[x for k,i,x in v['timing'] if k=='response.tool_call.done' and i==1]
    same=all(v[k]==ref[k] for k in ('kv','config','order','output','output_digest','unfinished'))
    rows.append(dict(case=spec,bits=int(bits),complete=tool,nonspoken=float(ns[1][0]),steps=int(ns[1][1]),from_start_s=v['calls'][0]['at_s'],same=same))
with (d/f'{tag}_short_ab.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
for b in (0,3):
    print("bits",b,[(k,st.median(x[k] for x in rows if x['bits']==b)) for k in ('complete','nonspoken','from_start_s')])
assert all(x['same'] for x in rows)
