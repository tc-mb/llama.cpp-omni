"""Loopback only. Receives tool calls without executing them."""
import argparse, base64, json, math, subprocess, time, wave, threading
from pathlib import Path
from time import perf_counter as now
import numpy as np
import requests, websocket

root = Path(__file__).resolve().parent
assets = root / 'fixtures'
parser = argparse.ArgumentParser()
parser.add_argument('label')
parser.add_argument('-n', type=int, default=3)
parser.add_argument('--assets', type=Path, default=assets)
parser.add_argument('--pad', type=int, default=0, help='Synthetic system filler repetitions')
parser.add_argument('--silent', type=int, default=0, help='Number of 1 s AV listening units before the command')
parser.add_argument('--listen-only', action='store_true',help='Use only the --silent units, no command')
parser.add_argument('--latency', action='store_true',help='Match local Desktop scheduling')
parser.add_argument('--cycle', action='store_true',help='Rotate six local frames instead of a static image')
parser.add_argument('--pace', action='store_true',help='Submit once per second, measuring scheduling lag')
parser.add_argument('--stream', action='store_true',help='Independent 1 Hz sender. Drain every commit, including after tool events.')
parser.add_argument('--ns-budgets',nargs=2,type=int,metavar=('LISTEN','SPEAK'),
                    help='Explicit experimental non-spoken steps per unit. Does not cap the total tool length.')
parser.add_argument('--repeat-every',type=int,default=0,help='Repeat the waveform every N seconds including within the tail')
parser.add_argument('--text', action='store_true',help='Use a text-only response prompt without tools')
parser.add_argument('--repeat', action='store_true',help='Request speech repetition in English with no tools')
parser.add_argument('--tail', type=int, default=2,help='Extra seconds of AV after the command')
parser.add_argument('--omit-tts', action='store_true')
parser.add_argument('--policy', type=Path)
parser.add_argument('--pause', type=float, default=1.0)
args = parser.parse_args()
if args.stream:
    args.pace = True
if args.repeat:
    args.text = True
assert args.label.replace('-','').replace('_','').isalnum()
out = root / 'results' / args.label
out.mkdir(parents=True, exist_ok=False)
policy = json.loads((args.policy or args.assets/'policy.json').read_text(encoding='utf-8'))
policy.update(generate_audio=False, use_tts=False)
if args.omit_tts:
    policy.pop('use_tts')
if args.latency:
    policy['config']['non_spoken_scheduling']='latency'
if args.ns_budgets:
    assert all(1 <= b <= 48 for b in args.ns_budgets)
    unit_policy = policy['config'].setdefault('unit_policy',{})
    for k,b in zip(('listening','speaking'),args.ns_budgets):
        unit_policy['non_spoken_budgets_while_'+k]=[b]
if args.text:
    policy['system'] = {'segments':[{'kind':'text','text':
        ('Repeat the user’s spoken words in English. Do not take any action.' if args.repeat else
         'Listen to the user. Describe the requested item in one short sentence. Do not take actions.')}],'tools':[]}
if args.pad:
    policy['system']['segments'][0]['text'] = 'Background for latency test.\n' + (' A short example of plain text for the desktop session.' * args.pad) + '\n' + policy['system']['segments'][0]['text']
with wave.open(str(args.assets/'click-test.wav'), 'rb') as f:
    assert (f.getnchannels(), f.getframerate(), f.getsampwidth()) == (1, 16000, 2)
    raw = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2')
def b64(x):
    return base64.b64encode(x).decode()
frames = [b64((args.assets/(stem+'.jpg')).read_bytes()) for stem in
          (['click-test','click-color','click-button','click-test-2','click-link','click-button-sequence']
           if args.cycle else ['click-test'])]
count = math.ceil((len(raw)+2400)/16000) + args.tail + args.silent
pcm = np.zeros(count*16000, dtype='<f4')
offset = args.silent*16000 + 2400
pcm[offset:offset+len(raw)] = raw.astype('<f4')/32768
if args.repeat_every:
    stride = 16000 * args.repeat_every
    assert stride >= len(raw) and not args.listen_only
    for start in range(offset+stride,len(pcm)-len(raw)+1,stride):
        pcm[start:start+len(raw)] = raw.astype('<f4')/32768
msgs = [json.dumps(dict(type='input.append', input=dict(input_id='sample'+str(k),
        audio_base64=b64(a.tobytes()), sample_rate=16000, video_frames=[frames[k%len(frames)]])),separators=(',',':'))
        for k,a in enumerate(pcm.reshape(-1,16000))]
if args.listen_only:
    assert args.silent > 0
    msgs = msgs[:args.silent]
def idle():
    import psutil
    if any(c.laddr.port==8066 and c.status==psutil.CONN_ESTABLISHED
           for c in psutil.net_connections(kind='tcp') if c.laddr):
        raise RuntimeError('Gateway has an active client')
    s = requests.get('http://127.0.0.1:19095/live', timeout=6).json()
    if s['status'] != 'ok' or s['sessions'] or s.get('stalled'):
        raise RuntimeError(s)
def session(i):
    idle()
    rec = dict(index=i, start=time.time(), pad=args.pad, silent=args.silent, units=[],
               frames=len(frames),policy=(args.policy or args.assets/'policy.json').name,
               paced=args.pace,late=[],text_only=not policy['system'].get('tools'),listen_only=args.listen_only)
    log = (out/f'{i}.jsonl').open('w',encoding='utf8')
    metrics_seen = set()
    start = now()
    ws = websocket.create_connection('ws://127.0.0.1:8066/v1/realtime?mode=omni',timeout=360,suppress_origin=True)
    stop = threading.Event()
    worker = None
    def recv():
        e = json.loads(ws.recv())
        kind = e['type']
        if kind in ('session.closed','session.error','error') or kind.startswith('response.audio.') or e.get('audio_base64'):
            raise RuntimeError(str(e)[:320])
        if kind == 'response.unit.metrics':
            metrics_seen.add(e.get('input_id'))
            if e.get('n_tts_tokens') or e.get('status') != 'ok':
                raise RuntimeError(str(e)[:320])
        # Never store the system prompt, audio, or up-front user data.
        if kind.startswith('response.'):
            print(json.dumps(dict(t=time.time(), event=e),ensure_ascii=False),file=log,flush=True)
        return e
    try:
        assert recv()['type'] == 'session.queue_done'
        ws.send(json.dumps(dict(type='session.init',payload=policy)))
        while True:
            e = recv()
            if e['type'] == 'session.created':
                cfg = e['session_config']
                assert cfg['input_mode']=='omni' and cfg['generate_audio'] is False
                rec['init'] = round(now()-start,4)
                print(i,'init',rec['init'],flush=True)
                break
        ws.settimeout(100)
        if args.stream:
            sent, errors = [], []
            rec.update(ns_budgets=args.ns_budgets,repeat_every=args.repeat_every)
            rec.update(stream=True, calls=[], send_ms=[])
            rec['input_start'] = time.time()
            t0 = now()
            def writer():
                try:
                    for k,m in enumerate(msgs):
                        if stop.wait(max(0,t0+k-now())):
                            return
                        sent.append(now())
                        rec['late'].append(round(sent[-1]-t0-k,4))
                        ws.send(m)
                        rec['send_ms'].append(round((now()-sent[-1])*1000,2))
                except Exception as ex:
                    errors.append(ex)
                    ws.shutdown()
            worker = threading.Thread(target=writer,daemon=True)
            worker.start()
            ws.settimeout(30)
            while len(rec['units']) < len(msgs) or len(metrics_seen) < len(msgs):
                if errors:
                    raise errors[0]
                e = recv()
                end = now()
                k = len(rec['units'])
                if e['type'] == 'response.tool_call.done':
                    if not e.get('call') or e.get('error') or rec['text_only']:
                        raise RuntimeError(str(e)[:320])
                    rec['calls'].append(dict(unit=k,call=e['call'],at=round(end-t0,4)))
                if e['type'] == 'response.unit.committed':
                    if k >= len(sent) or e['unit_index'] != k:
                        raise RuntimeError(('commit order',k,e))
                    rec['units'].append(round(end-sent[k],4))
                    print(i,k,'input to commit',rec['units'][-1],flush=True)
            if metrics_seen != {'sample'+str(k) for k in range(len(msgs))}:
                raise RuntimeError(('missing metrics',metrics_seen))
            rec['elapsed'] = round(now()-t0,4)
            rec['over_1s'] = sum(t>1 for t in rec['units'])
            return rec
        for k,m in enumerate(msgs):
            if args.pace and k:
                time.sleep(max(0,t0+k-now()))
            t = now()
            if k == 0:
                t0 = t
                rec['input_start'] = time.time()
            if k == args.silent:
                utterance = t
            if args.pace:
                rec['late'].append(round(t-t0-k,4))
            ws.send(m)
            while True:
                e = recv()
                end = now()
                if e['type']=='response.spoken.delta' and rec['text_only']:
                    print('text:',ascii(e.get('steps')),flush=True)
                if e['type'] in ('response.unit.committed','response.tool_call.done'):
                    rec['units'].append(round(end-t,4))
                    print(i,k,e['type'],rec['units'][-1],flush=True)
                    if e['type'] == 'response.tool_call.done':
                        if not e.get('call') or e.get('error') or rec['text_only']:
                            rec['invalid_tool_event'] = e.get('error') or 'unexpected call'
                            raise RuntimeError(rec['invalid_tool_event'])
                        rec.update(call=e.get('call'),input_to_call=round(end-t0,4),
                                   speech_to_call=round(end-utterance,4) if k>=args.silent else None)
                        return rec
                    break
        # The last metrics event typically follows committed. Keep it out
        # of the measured service time and preserve early tool completion.
        if 'sample'+str(len(msgs)-1) not in metrics_seen:
            ws.settimeout(2)
            try:
                for _ in range(8):
                    if recv()['type']=='response.unit.metrics':
                        break
            except websocket.WebSocketTimeoutException:
                pass
        return rec
    finally:
        stop.set()
        if worker:
            worker.join(2)
        rec['end'] = time.time()
        try:
            ws.send('{"type":"session.close"}')
        finally:
            ws.close()
            log.close()
            with (out/'sessions.jsonl').open('a', encoding='utf-8') as f:
                print(json.dumps(rec,ensure_ascii=False),file=f)

idle()
with (out/'gpu.csv').open('w') as gpu:
    smi = subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,memory.used,memory.free,clocks.sm,pstate,utilization.gpu,power.draw,utilization.memory','--format=csv,nounits','-lms','150'],stdout=gpu)
    try:
        for i in range(args.n):
            r = session(i)
            print(json.dumps(r),flush=True)
            time.sleep(args.pause)
            idle()
    finally:
        smi.terminate()
        smi.wait(timeout=5)
