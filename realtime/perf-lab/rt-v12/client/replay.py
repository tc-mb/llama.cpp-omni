"""Reuse v10 media and the 1 Hz producer, no audio generation, no tool dispatch."""
import argparse, json, http.client, socket, sys, time, statistics, math, hashlib
from pathlib import Path

LAB=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(LAB/'reaction'))
import run as rx
from run import check
require=check.require
HOST='127.0.0.1'
def media(case):
    a=argparse.Namespace(case=case,seconds=4,silent=0,repeat=0,cycle=False,desktop=False,text=False,budgets=None,native_schedule=False)
    if case in ('green','red'):
        a.mode='card'; a.trial=1 if case=='green' else 2
        a.seconds=rx.design(a.trial)['seconds']
        p,msg=rx.media(a)
    else:
        if case=='desk': a.desktop=a.cycle=True; a.silent=3; a.repeat=7; a.seconds=16
        elif case=='static': a.desktop=True; a.silent=5; a.seconds=14
        elif case=='late': a.silent=5; a.seconds=10
        elif case=='text': a.text=True; a.seconds=8
        p,msg=check.media(a)
    require(p['input_mode']=='omni' and p['fc_duplex'] and not p['generate_audio'] and not p['use_tts'],'unexpected policy')
    a.media_hash=hashlib.sha256(''.join(msg).encode()).hexdigest()
    a.policy_hash=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()
    return a,p,msg

def score(case,v):
    calls=v['calls'];lag=v['commit_latency_ms']
    def valid(c):
        name=c['call'].get('name')
        args=c['call'].get('arguments')
        if not isinstance(args,dict):return False
        if case in ('short','late'):
            return name=='click' and all(type(args.get(k)) is int and 0<=args[k]<=1000 for k in ('x','y'))
        return case!='text' and name=='card_event' and isinstance(args.get('action_id'),str) and bool(args['action_id'])
    d=dict(n=len(lag),median_ms=statistics.median(lag),p95_ms=sorted(lag)[math.ceil(.95*len(lag))-1],
           over_1s=sum(x>1000 for x in lag),executed=False,completed_calls=len(calls),
           valid_calls=sum(valid(c) for c in calls),
           tool_done_ms=[dt for k,i,dt in v['timing'] if k=='response.tool_call.done'])
    ref=LAB/'still-v10'/'results'/('av2_'+case+'.guard.json')
    if ref.exists():
        b=json.loads(ref.read_text('utf-8-sig'))
        d['v10_same_output']=v['output_digest']==b['output_digest']
        d['v10_same_calls']=[(x['unit'],x['call']) for x in calls]==[(x['unit'],x['call']) for x in b['calls']]
    if case in ('short','late'):
        # Visible rectangle annotated on click-test.jpg, no UI dispatch.
        d['inside_button_bbox']=None
        if hashlib.sha256((LAB/'fixtures/click-test.jpg').read_bytes()).hexdigest()=='8aefe39ccfd7bff042aa63c663fecad9ba5ddaa383dd058788681b35084252ce':
            d['inside_button_bbox']=[valid(c) and 92<=c['call']['arguments']['x']*.64<232 and
                                     680<=c['call']['arguments']['y']*.84<820 for c in calls]
    elif case=='green':
        g=rx.design(1)['first_green']
        onset_ms=g*1000+v['send_late_ms'][g]
        d['green_hit']=len(calls)==1 and calls[0]['unit']>=g and calls[0]['call']==dict(name='card_event',arguments=dict(action_id='press_button'))
        d['green_to_done_ms']=round(calls[0]['at_s']*1000-onset_ms,2) if d['green_hit'] else None
    elif case=='red': d['no_false_trigger']=not calls and not v['unfinished']
    return d

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('case',choices='short desk green red text static late'.split())
    ap.add_argument('--port',default=19096,type=int)
    ap.add_argument('--gateway',default=8067,type=int)
    ap.add_argument('--run',action='store_true')
    ap.add_argument('--output',type=Path)
    opt=ap.parse_args()
    a,p,msg=media(opt.case)
    if not opt.run:
        ref=json.loads((LAB/'still-v10'/'results'/('av2_'+opt.case+'.guard.json')).read_text('utf-8-sig'))
        require(ref['commits']==len(msg),'bad fixture')
        print(json.dumps(dict(offline=True,frames=len(msg),reference=score(opt.case,ref))))
        return
    import websocket,psutil
    require(not any(c.laddr and c.laddr.port in (8066,opt.gateway,opt.port) and c.status=='ESTABLISHED' for c in psutil.net_connections('tcp')),'active connections')
    conn=http.client.HTTPConnection(HOST,opt.port,timeout=6)
    try:
        conn.request('GET','/live')
        live=json.load(conn.getresponse())
        require(live['status']=='ok' and live['sessions']==0 and not live.get('stalled'),'busy')
    finally: conn.close()
    sock=socket.create_connection((HOST,opt.gateway),timeout=6)
    sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    ws=websocket.create_connection('ws://%s:%s/v1/realtime?mode=omni'%(HOST,opt.gateway),
        socket=sock,timeout=360,suppress_origin=True,redirect_limit=0)
    try:
        ws.settimeout(360)
        require(json.loads(ws.recv())['type']=='session.queue_done','gateway busy')
        begin=time.perf_counter()
        ws.send(json.dumps(dict(type='session.init',payload=p)))
        while True:
            e=json.loads(ws.recv())
            require(e['type'] not in ('session.closed','session.error','error'),'init error '+str(e)[:180])
            if e['type']=='session.created':
                c=e['session_config']
                require(c['input_mode']=='omni' and c['generate_audio'] is False,'unexpected mode')
                break
        init=time.perf_counter()-begin
        ws.settimeout(40)
        metrics=[]
        class Tap:
            def __getattr__(self,k):return getattr(ws,k)
            def recv(self):
                raw=ws.recv()
                item=json.loads(raw)
                if item['type']=='response.unit.metrics':
                    metrics.append({k:item[k] for k in ('unit_index','wall_clock_ms','queue_wait_ms','prefill_submit_ms','generate_ms','non_spoken_steps','vision_slices','vision_tokens','kv_cache_length','n_tts_tokens','av_submit_lead_ms') if k in item})
                return raw
        stamp=time.time()
        val=check.replay(Tap(),msg,False,True)
        require(len(metrics)==len(msg),'missing metrics')
        val.update(init_s=round(init,3),epoch_s=stamp,unit_metrics=metrics,config=vars(a),summary=score(opt.case,val))
    finally:
        try:
            if ws.connected:ws.send('{"type":"session.close"}')
        finally: ws.close()
    if opt.output:
        opt.output.write_text(json.dumps(val,ensure_ascii=True)+'\n',encoding='utf-8')
        print(json.dumps(val['summary']))
    else: print(json.dumps(val,ensure_ascii=True))
if __name__=='__main__':main()
