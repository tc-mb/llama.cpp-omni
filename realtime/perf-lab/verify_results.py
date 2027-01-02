"""Offline validation of the saved local runs. Doesn't connect or run tools."""
from pathlib import Path
import json
from statistics import median

root = Path(__file__).resolve().parent/'results'
reference = {'name':'click','arguments':{'x':158,'y':850}}
def read(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]

def verify(run,n,kind):
    records = read(root/run/'sessions.jsonl')
    assert len(records)==n, run
    for i,r in enumerate(records):
        events = [row['event'] for row in read(root/run/f'{i}.jsonl')]
        assert all(not e['type'].startswith('response.audio.') for e in events)
        called = [e.get('call') for e in events if e['type']=='response.tool_call.done']
        metrics = [e for e in events if e['type']=='response.unit.metrics']
        assert metrics and all(e['status']=='ok' and e['n_tts_tokens']==0 and e['vision_tokens']>0 for e in metrics)
        if kind=='tool':
            assert r.get('call')==reference and called==[reference], run
            assert len(r['units'])==2 and abs(sum(r['units'])-r['input_to_call'])<.01
        else:
            assert not called, (run,called)
            assert len(metrics)==len(r['units'])
            assert [m['input_id'] for m in metrics]==['sample'+str(k) for k in range(len(metrics))]
            if kind=='listen':
                assert all(e['reason']=='no_action' for e in events if e['type']=='response.non_spoken.end')
                assert all(e['reason']=='listen' for e in events if e['type']=='response.spoken.end')
            if kind=='text':
                spoken = ''.join(s.get('text','') for e in events if e['type']=='response.spoken.delta'
                                 for s in e.get('steps',[]))
                assert spoken.strip(), (run,i,'no text')
                print(run,i,ascii(spoken))
    if kind=='tool':
        values=[r['input_to_call'] for r in records]
        print(run, n, values, 'median excluding cold' if run in ('deployed','final-short') else 'median',
              median(values[1:] if run in ('deployed','final-short') else values))
    else:
        units=[v for r in records for v in r['units']]
        print(run, len(units),'units, median',median(units),'over 1s',sum(v>1 for v in units))

if __name__=='__main__':
    for sample in [('live26',3,'tool'),('deployed',6,'tool'),('desktop-paced',2,'listen'),
                   ('desktop-speech',1,'text'),('after-long',3,'tool'),('final-short',5,'tool'),
                   ('final-text',2,'text'),('final-desktop',1,'listen'),('final-return',2,'tool'),
                   ('text-budget1',2,'text')]:
        verify(*sample)
