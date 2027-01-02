import collections, time, sys
from pathlib import Path
p = Path('/proc') / sys.argv[1] / 'task'
prev = {}
while p.is_dir():
    cur = {}
    changes = collections.Counter()
    for d in p.iterdir():
        try:
            fields = (d/'stat').read_text().split(') ')[-1].split()
            st = dict(line.split(':',1) for line in (d/'status').read_text().splitlines())
            s = tuple(map(int,(fields[11],fields[12],st['voluntary_ctxt_switches'],st['nonvoluntary_ctxt_switches'])))
        except (FileNotFoundError,ProcessLookupError):
            continue
        cur[d.name] = s
        a = prev.get(d.name,(0,)*4)
        u,k,v,n = [i-j for i,j in zip(s,a)]
        changes.update(user=u,kernel=k,sleep=v,preempt=n,busy=int(u+k>1),waking=int(v>10))
    print(time.strftime('%H:%M:%S'),len(cur),*changes.values(),flush=True)
    prev=cur
    time.sleep(.5)
