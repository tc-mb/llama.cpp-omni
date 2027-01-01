"""Use one Q6-down MoE layer's memory to extend the v7 cache on layers 0..26."""
from pathlib import Path
from csv import DictReader
root=Path.home()/'minicpm55'
src=root/'perf-hot-v6/two.tsv'
out=root/'perf-rt-v12/wide.tsv'
with (Path(__file__).resolve().parent.parent/'hot-v5/history/prior.csv').open() as f:
    rows=list(DictReader(f))
assert len(rows)==40*256
data=[list(map(int,l.split())) for l in src.read_text().splitlines()]
assert len(data)==27*256
budget=sum(int(r['bytes']) for r in rows if int(r['layer'])==28)
assert budget==498*2**20
used=sum(n for l,i,n,j,h in data if j>=0)
slots=[0]*27
for l,e,n,j,h in data:
    assert data[256*l+e]==[l,e,n,j,h]
    assert int(rows[256*l+e]['hits'])==h and int(rows[256*l+e]['bytes'])==n
    if j>=0:slots[l]+=1
print('v7 slots',sum(slots),used/2**20)
for row in sorted((r for r in data if r[3]<0),key=lambda r:-r[4]/r[2]):
    l,e,n,j,h=row
    if budget>=n:
        budget-=n
        row[3]=slots[l]
        slots[l]+=1
print('v12 slots',sum(slots),'MiB',sum(n for l,e,n,j,h in data if j>=0)/2**20,'unused',budget/2**20)
for ll,num in enumerate(slots):
    assert sorted(j for l,e,n,j,h in data if l==ll and j>=0)==list(range(num))
out.write_text(''.join(' '.join(map(str,row))+'\n' for row in data))
