"""Summarize measurements without mixing listening units and early tool calls."""
from pathlib import Path
import json, csv, math, statistics as st

root = Path(__file__).resolve().parent/'results'
def pct(seq, p):
    return sorted(seq)[max(0,math.ceil(len(seq)*p)-1)]
def med(seq):
    return round(st.median(seq),4) if seq else None
def report(path):
    sessions = [json.loads(s) for s in path.read_text(encoding='utf8').splitlines()]
    name = path.parent.name
    if not sessions:
        return
    already_loaded = (name in {'live26','after-long','desktop-paced','desktop-speech','speech-repeat','text-only',
                               'translate','final-return','final-desktop','final-text','text-budget1'}
                      or name.endswith(('desk','listen')))
    warm = sessions if already_loaded else sessions[1:]
    gpu = list(csv.reader((path.parent/'gpu.csv').open()))[1:]
    events = [json.loads(line)['event'] for f in path.parent.glob('[0-9]*.jsonl')
              for line in f.read_text(encoding='utf8').splitlines()]
    metrics = [e for e in events if e['type']=='response.unit.metrics']
    calls = [s['speech_to_call'] for s in warm if s.get('call') and s.get('speech_to_call') is not None]
    raw = [t for s in sessions for t in s['units']]
    return dict(run=name,n=len(sessions),first_init=sessions[0]['init'],
        warm_init=med([s['init'] for s in warm]),
        first_unit_p50=med([s['units'][0] for s in warm if s['units']]),
        speech_call_p50=med(calls),call_count=sum(bool(s.get('call')) for s in sessions),
        reference_calls=sum(s.get('call')==dict(name='click', arguments={'x':158,'y':850}) for s in sessions),
        invalid_calls=sum(e['type']=='response.tool_call.done' and not e.get('call') for e in events),
        n_units=len(raw),mean_s=round(st.mean(raw),4) if raw else None,
        median_s=med(raw),p95_s=pct(raw,.95) if raw else None,max_s=max(raw,default=None),
        over_1s=sum(t>1 for t in raw),
        gpu_peak_mib=max((int(x[1]) for x in gpu if len(x)>=8),default=None),
        free_min_mib=min((int(x[2]) for x in gpu if len(x)>=8),default=None),
        first_kv=metrics[0]['kv_cache_length'] if metrics else None,
        metrics=len(metrics),tts_tokens=sum(e.get('n_tts_tokens') or 0 for e in metrics))

if __name__ == '__main__':
    rows = list(filter(None, map(report, sorted(root.glob('*/sessions.jsonl')))))
    with (root/'summary.csv').open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r['run'], r['first_unit_p50'],r['speech_call_p50'],r['mean_s'],r['p95_s'],r['gpu_peak_mib'],r['first_kv'])
