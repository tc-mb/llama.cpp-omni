"""Verify actual GPU kernel overlap from Nsight Systems node-level events."""
import sqlite3
import sys
from pathlib import Path
from statistics import median

db = sqlite3.connect(Path(sys.argv[1]).resolve().as_uri()+'?mode=ro',uri=True)
rows = db.execute('''select k.start,k.end,k.streamId,s.value from CUPTI_ACTIVITY_KIND_KERNEL k
 join StringIds s on s.id=k.shortName order by k.start''').fetchall()
prefill, = {r[2] for r in rows if r[3]=='minicpm_mmq'}
decode = {r[2] for r in rows if r[3]=='cpm_top8'}
assert prefill not in decode and len(decode)==2
p = [r for r in rows if r[2]==prefill]
noise = max(a[1]-b[0] for stream in decode|{prefill}
            for seq in [[r for r in rows if r[2]==stream]]
            for a,b in zip(seq,seq[1:]))
threshold = max(3000,noise+1)
print(f"largest same-stream overlap {noise} ns, minimum counted overlap {threshold} ns")
for stream in sorted(decode):
    d = [r for r in rows if r[2]==stream]
    pairs = []
    j = 0
    for a,b,_,name in d:
        while j<len(p) and p[j][1]<=a:
            j += 1
        k=j
        while k<len(p) and p[k][0]<b:
            t = min(p[k][1],b)-max(p[k][0],a)
            if t>=threshold:
                pairs.append((name,p[k][3],t))
            k+=1
    matches = [t for x,y,t in pairs if (x,y)==('cpm_top8','minicpm_mmq')]
    print(f"streams {prefill}/{stream}, all kernel overlaps {len(pairs)}, "
          f"sum of intersections {sum(r[2] for r in pairs)/1e3:.3f} us, "
          f"MMQ + CUTLASS pairs {len(matches)}, "
          f"median {median(matches)/1e3 if matches else 0:.3f} us, "
          f"total {sum(matches)/1e3:.3f} us")
