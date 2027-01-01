"""Check local v5 replays against v4. Operates on saved JSON and filtered [prof] lines."""
import statistics as st
from compare import results, here, read, same, json, measure
import sys
from pathlib import Path
labels=['short0','text','green','desk','short1','short2']
if __name__=='__main__':
    snapshots=[]
    for label in labels:
        src='short' if label.startswith('short') else label
        d=read('live_'+label)
        ref=json.loads((here.parent/'live26/results'/('run_'+src+'.json')).read_text())
        assert same(d,ref)=='equal',label
        assert not d['unfinished'] and all(x.get('n_tts_tokens',0)==0 for x in d['unit_metrics'])
        c=d['commit_latency_ms']
        done=[(k,t) for event,k,t in d['timing'] if event=='response.tool_call.done']
        if src=='green':
            assert len(d['calls'])==1 and d['calls'][0]['unit']==7
            assert d['calls'][0]['call']==dict(name='card_event',arguments={'action_id':'press_button'})
        print(label,len(c),'init',d['init_s'],'p50',round(st.median(c),2),'max',max(c),'over1',sum(t>1000 for t in c),'tool',done)
        snapshots.append(d)
    log=results/'live.log'
    if len(sys.argv)>1:
        with Path(sys.argv[1]).open() as h:
            lines=[s for s in h if '[prof]' in s][:4*sum(s['commits'] for s in snapshots)]
        assert len(lines)==4*sum(s['commits'] for s in snapshots)
        log.write_text(''.join(lines))
    frames=measure(log,['live_'+n for n in labels],'live.csv')
    long_ns=[x for x in frames if x['run']=='live_text'][:2]
    print('45+25 steps divided by whole non-spoken slot duration',round(70000/sum(x['ns'] for x in long_ns),2))
    print('verified frames',len(frames))
