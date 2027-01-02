"""Offline analysis of exact tool deltas and independently clocked AV input."""
import csv, json, math, statistics, sys
from pathlib import Path
from collections import defaultdict

root = Path(__file__).resolve().parent
def records(path):
    return [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]

def analyze(name):
    path = root / 'results' / name
    runs = records(path/'sessions.jsonl')
    spans = []
    commits = []
    bodies = []
    for r in runs:
        if 'init' not in r:
            raise ValueError((name,'initialization failure',r['index']))
        sessions = records(path/f"{r['index']}.jsonl")
        calls = defaultdict(list)
        metrics = {}
        completed = []
        for event in sessions:
            e = event['event']
            ty = e['type']
            assert not ty.startswith('response.audio.')
            if ty == 'response.unit.metrics':
                assert e['n_tts_tokens']==0 and e['status']=='ok'
                assert e['input_id'] not in metrics
                metrics[e['input_id']] = e
            elif ty == 'response.unit.committed':
                completed.append(e['unit_index'])
            elif ty == 'response.tool_call.delta':
                calls[e['tool_call_id']].append(e)
            elif ty == 'response.tool_call.done':
                assert not e.get('error') and e.get('call')
                parts = calls.pop(e['tool_call_id'])
                text = ''.join(s['text'] for p in parts for s in p['steps'])
                assert text == e['full_text']
                bodies.append(e['call'])
                # Only count the known 27 consecutive ASCII pieces in the
                # second input unit of this specific 30-piece tool fixture.
                # Exclude both the first unit and the spoken channel entirely.
                in_unit = [p for p in parts if p['unit_index']==1]
                if (len(parts)==30 and len(in_unit)==27 and text.isascii()
                        and all(len(p['steps'])==1 for p in parts)):
                    duration = in_unit[-1]['enqueue_ts']-in_unit[0]['enqueue_ts']
                    spans.append(round(26/duration,3))
        if r.get('stream'):
            count=len(r['units'])
            assert completed == list(range(count)) and len(r['late'])==count
            assert set(metrics) == {f'sample{k}' for k in range(count)}
            commits.extend(r['units'])
    m = statistics.median
    with (path/'gpu.csv').open() as f:
        rows = list(csv.reader(f))[1:]
    output = dict(label=name,runs=len(runs),init_s=[r['init'] for r in runs],
                  deltas_per_s=spans,delta_median=m(spans) if spans else None,
                  calls=bodies,gpu_peak_MiB=max(int(g[1]) for g in rows))
    if commits:
        output.update(units=len(commits),p50_s=round(m(commits),4),
            p95_s=sorted(commits)[math.ceil(.95*len(commits))-1],max_s=max(commits),
            last_s=commits[-1],over_1s=sum(t>1 for t in commits),
            max_send_lag_s=max(max(r['late']) for r in runs))
    elif all('input_to_call' in r for r in runs):
        output.update(first_s=m(r['units'][0] for r in runs),
                      second_s=m(r['units'][1] for r in runs),
                      total_s=m(r['input_to_call'] for r in runs))
        if len(runs)>1:
            output.update(warm_s=round(m(r['input_to_call'] for r in runs[1:]),4))
    return output

if __name__ == '__main__':
    for name in sys.argv[1:]:
        print(json.dumps(analyze(name),ensure_ascii=False))
