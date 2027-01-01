"""Recompute stock host API scopes from an existing trace. Offline only.
Run python3 stock.py > results/stock.txt. Also emits per-frame and per-step CSV.
"""
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import json
import statistics as st

ROOT = Path(__file__).resolve().parent / 'results'


@dataclass
class Span:
    tid: int
    name: str
    a: int
    b: int
    fields: dict

    @property
    def ms(self):
        return (self.b-self.a)/1000

    def includes(self, x):
        return self.tid == x.tid and self.a <= x.a and self.b >= x.b


def parse(path):
    pending = defaultdict(list)
    events = defaultdict(list)
    for line in path.read_text().splitlines():
        t, clock, event, *fields = line.split()
        tid = int(t)
        stamp = round(float(clock)*1e6)
        key = event[:-1]
        stack = pending[tid, key]
        if event.endswith('p'):
            stack.append((stamp, dict((k,int(v)) for k,v in (f.split('=') for f in fields))))
        else:
            assert event.endswith('r') and stack, line
            start, payload = stack.pop()
            assert start <= stamp
            events[key].append(Span(tid,key,start,stamp,payload))
    assert not any(pending.values()), {k: v for k,v in pending.items() if v}
    for key in events:
        events[key].sort(key=lambda e:e.a)
    return events


def union_ms(spans):
    total = end = 0
    for s in sorted(spans,key=lambda s:s.a):
        total += max(0,s.b-max(end,s.a))
        end = max(end,s.b)
    return total/1000


def profile(span, events):
    within = lambda key: [s for s in events[key] if span.includes(s)]
    row = dict(ms=span.ms)
    for key in ('cpu','gpu','copy','stream'):
        xs = within(key)
        row[key+'_n'] = len(xs)
        row[key+'_ms'] = union_ms(xs)
    row['cpu_pct'] = row['cpu_ms']*100/span.ms
    for direction, kind in [('h2d',1),('d2h',2),('d2d',3)]:
        xs = [s for s in within('copy') if s.fields['kind']==kind]
        row[direction+'_MiB'] = sum(s.fields['size'] for s in xs)/(1<<20)
        row[direction+'_ms'] = union_ms(xs)
    return row


def save(name, rows):
    with (ROOT/name).open('w',encoding='utf-8',newline='') as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        for row in rows:
            out.writerow({k: round(v,4) if type(v) == float else v for k,v in row.items()})


def combined(rows):
    mean = lambda key: sum(d[key] for d in rows)/len(rows)
    print('  count',len(rows),'avg_ms/median_ms',round(mean('ms'),3),round(st.median(d['ms'] for d in rows),3),
          'CPU graph mean ms /pct',round(mean('cpu_ms'),3),round(100*mean('cpu_ms')/mean('ms'),2),
          'CUDA backend graph host ms',round(mean('gpu_ms'),3),
          'cudaMemcpyAsync host ms',round(mean('copy_ms'),3),
          'cudaStreamSynchronize host ms', round(mean('stream_ms'),3),
          'H2D MiB',round(mean('h2d_MiB'),3),'D2H MiB',round(mean('d2h_MiB'),3))


def analyze():
    events = parse(ROOT/'trace263.txt')
    traces = {name:json.loads((ROOT/f'{name}.json').read_text(encoding='utf-8-sig'))
              for name in ('scoped3','scoped','clean1')}
    ref = traces['scoped3']
    for name, d in traces.items():
        assert all(d[k] == ref[k] for k in ('kv','output_digest','order','config','commits'))
        print(name,'input-to-done s',d['calls'][0]['at_s'],'backend ms',d['backend_wall_ms'],
              'client commits ms',d['commit_latency_ms'])
    n = ref['commits']
    assert all(len(events[k])==n for k in ['vision','fused','spoken','other'])
    phases = []
    steps = []
    print('CPU/GPU graph compute calls and CUDA calls are HOST ranges, potentially nested. Byte counts are API requests.')
    for i in range(n):
        vision, pref, spoken, other = [events[k][i] for k in ['vision','fused','spoken','other']]
        assert vision.b <= pref.a <= pref.b <= spoken.a <= spoken.b <= other.a <= other.b
        assert pref.tid == spoken.tid == other.tid
        audio, = (x for x in events['audio'] if x.b <= pref.a and x.a >= (events['other'][i-1].b if i else vision.a-100000))
        llm = Span(pref.tid,'llm',pref.a,other.b,{})
        whole = (other.b - min(vision.a,audio.a))/1000
        wall = ref['backend_wall_ms'][i]
        assert abs(whole-wall)<20,(i,whole,wall)
        substeps = []
        for stage in [pref,spoken,other]:
            fs = [f for f in events['fwd'] if stage.includes(f)]
            assert len(fs) >= 1
            for f in fs:
                s = dict(frame=i,step=len(substeps),phase=stage.name,n=f.fields['n'],**profile(f,events))
                substeps.append(s)
                steps.append(s)
        assert substeps[0]['n']>1 and all(s['n']==1 for s in substeps[1:])
        single = substeps[1:]
        cpu = profile(llm,events)['cpu_ms']
        assert abs(cpu-sum(s['cpu_ms'] for s in substeps))<.05
        row = dict(frame=i,backend_ms=wall,measured_ms=whole,vision_ms=vision.ms,audio_ms=audio.ms,
                   encoder_span_ms=(max(vision.b,audio.b)-min(vision.a,audio.a))/1000,
                   prefill_ms=pref.ms,prefill_n=substeps[0]['n'],spoken_ms=spoken.ms,other_ms=other.ms,
                   decode_ms=spoken.ms+other.ms,single_count=len(single),
                   single_fwd_ms=sum(s['ms'] for s in single),single_cpu_ms=sum(s['cpu_ms'] for s in single),
                   all_cpu_pct_wall=100*cpu/wall,**{'llm_'+k:v for k,v in profile(llm,events).items()})
        phases.append(row)
        print('frame',i,'encoder/prefill/spoken/nonspoken ms',*[round(row[k],2) for k in
            ('encoder_span_ms','prefill_ms','spoken_ms','other_ms')],'CPU ms/pct wall',round(cpu,2),round(row['all_cpu_pct_wall'],2))
        combined(single)
    save('stock_frames.csv',phases)
    save('stock_steps.csv',steps)
    assert sum(1 for s in steps if s['n']==1) == 67 and all(s['cpu_n']==13 for s in steps if s['n']==1)
    assert sum(1 for s in steps if s['n']>1) == 4
    for label, group in [('All single token', [s for s in steps if s['n']==1]),('All prefill', [s for s in steps if s['n']>1])]:
        print(label)
        combined(group)
    print('Frame totals (ms)',{k: round(sum(p[k] for p in phases),3) for k in
                 ['backend_ms','encoder_span_ms','prefill_ms','spoken_ms','other_ms','decode_ms',
                  'single_fwd_ms','single_cpu_ms','llm_cpu_ms','llm_copy_ms','llm_stream_ms','llm_gpu_ms']})


def proc_summary():
    # This is a separate session (scoped.json); no per-forward alignment.
    threads = defaultdict(list)
    with (ROOT/'proc26.csv').open() as f:
        for r in csv.DictReader(f):
            threads[int(r['tid']),int(r['start_ticks'])].append(r)
    totals, = [v for (tid,epoch),v in threads.items() if tid == 0]
    start = totals[0]['mono_s']
    keys = ['run_ns','wait_ns','voluntary','involuntary','user_ticks','sys_ticks']
    def delta(rows, key):
        base = int(rows[0][key]) if rows[0]['mono_s']==start else 0
        return int(rows[-1][key])-base
    table = []
    for (tid, epoch), rows in threads.items():
        if not tid:
            continue
        table.append(dict(tid=tid,start_ticks=epoch,first_seen=rows[0]['mono_s'],
                          last_seen=rows[-1]['mono_s'],**{key:delta(rows,key) for key in keys}))
    for key in keys:
        assert sum(r[key] for r in table)==delta(totals,key)
    table.sort(key=lambda r:r['voluntary'],reverse=True)
    save('stock_sched.csv',table)
    def report(rows):
        s = {k:sum(r[k] for r in rows) for k in keys}
        # CLK_TCK=100 on the measured WSL host.
        print('  n',len(rows),'voluntary/involuntary',s['voluntary'],s['involuntary'],
              'run/ready-wait ms',round(s['run_ns']/1e6,3),round(s['wait_ns']/1e6,3),
              'user/system ms',10*s['user_ticks'],10*s['sys_ticks'])
    print('Independent scoped.json, /proc window including idle and init; not trace263.')
    print('Window seconds',round(float(totals[-1]['mono_s'])-float(start),3),
          'threads min/max', min(int(r['nthreads']) for r in totals),max(int(r['nthreads']) for r in totals))
    report(table)
    print('10 most voluntarily descheduled threads:')
    report(table[:10])
    print('Per-thread voluntary count (top 10)', [r['voluntary'] for r in table[:10]])
    print('Observed totals omit work between thread exit and last observed sample.')


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError('Use normal Python to keep validation enabled')
    analyze()
    proc_summary()
