r"""Local fixture replay, independent 1 Hz producer. No OS action or tool execution.
Run with Windows Python in the project directory, using perf-lab/stream/check.py.
Only --run touches the local server, only --self-test runs by default.
"""
import argparse, array, base64, hashlib, json, math, os, pathlib, sys, threading, time, wave
from time import perf_counter as now

BASE = pathlib.Path(r"D:\llama-omni-models\perf-lab" if os.name == "nt" else "/mnt/d/llama-omni-models/perf-lab")
def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def media(args):
    root=BASE/"fixtures"
    p=BASE/"fc/desktop-policy.json" if args.desktop else root/("translate.json" if args.text else "policy.json")
    policy=json.loads(p.read_text("utf-8"))
    policy.update(generate_audio=False,use_tts=False)
    if not getattr(args,"native_schedule",False):
        policy["config"]["non_spoken_scheduling"]="latency"
    if args.budgets:
        d=policy["config"].setdefault("unit_policy",{})
        for name,b in zip(["listening","speaking"],args.budgets):
            require(1<=b<=48,"budget range")
            d["non_spoken_budgets_while_"+name]=[b]
    require(policy["fc_duplex"] and sys.byteorder=="little","O5 FC, LE only")
    with wave.open(str(root/"click-test.wav"),"rb") as f:
        require((f.getnchannels(),f.getsampwidth(),f.getframerate())==(1,2,16000),"invalid WAV")
        raw=array.array("h",f.readframes(f.getnframes()))
    wave_f=array.array("f",(x/32768 for x in raw))
    pcm=array.array("f",[0.0])*(16000*args.seconds)
    require(args.silent>=0 and args.repeat>=0,"invalid timing")
    offset=args.silent*16000+2400
    require(offset+len(raw)<=len(pcm),"utterance does not fit")
    stride=(args.repeat or args.seconds)*16000
    require(stride>=len(raw),"overlapping fixture utterance")
    for p in range(offset,len(pcm)-len(raw)+1,stride):
        pcm[p:p+len(raw)]=wave_f
    names=["click-test","click-color","click-button","click-test-2","click-link","click-button-sequence"]
    jpg=[base64.b64encode((root/(stem+".jpg")).read_bytes()).decode() for stem in (names if args.cycle else names[:1])]
    return policy, [json.dumps(dict(type="input.append",input=dict(
        input_id="sample"+str(i),sample_rate=16000,video_frames=[jpg[i%len(jpg)]],
        audio_base64=base64.b64encode(pcm[i*16000:(i+1)*16000]).decode())),separators=(",",":"))
        for i in range(args.seconds)]

def replay(ws,msgs,reply=True,expect=False):
    lock=threading.Lock()
    stop=threading.Event()
    sent=[]; order=[]; commits=[]; calls=[]; metrics=[]; errors=[]
    timing=[]; output=[]; tool_ids={}; digest=hashlib.sha256()
    def send(raw, item):
        with lock:
            if item[0]=="av": sent.append(now()-t0)
            order.append(item)
            ws.send(raw)
    def writer():
        try:
            for k,m in enumerate(msgs):
                if stop.wait(max(0,t0+k-now())): return
                send(m,("av",k))
        except BaseException as ex:
            errors.append(ex)
            ws.shutdown()
    t0=now()
    thread=threading.Thread(target=writer,daemon=True)
    thread.start()
    try:
        while len(commits)<len(msgs) or len(metrics)<len(msgs):
            if errors: raise errors[0]
            e=json.loads(ws.recv())
            tm=now()-t0
            k=e.get("unit_index")
            key=e["type"]
            require(key not in ("session.closed","session.error","error","response.warning")
                    and not key.startswith("response.audio.") and not e.get("audio_base64"),"unexpected event "+key)
            if not key.startswith("response."): continue
            if key in ("response.tool_call.begin","response.tool_call.delta","response.tool_call.done","response.spoken.delta","response.think.delta"):
                timing.append((key,k,round(1000*(tm-sent[k]),2)))
            if key=="response.unit.metrics":
                i=len(metrics)
                require(i<len(sent) and e["input_id"]=="sample"+str(i) and e["status"]=="ok"
                        and not e.get("n_tts_tokens"),"metrics ID, status or TTS mismatch")
                lead=e.get("av_submit_lead_ms")
                require(not expect or lead is not None,"pipeline inactive")
                require(lead is None or (k==i and lead>=0),"pipeline metric index/lead")
                metrics.append((k,lead,e.get("kv_cache_length"),e.get("wall_clock_ms")))
                continue
            if key=="response.unit.committed":
                require(k==len(commits) and k<len(sent),"missing, duplicate or out-of-order commit")
                commits.append(tm)
            if key=="response.tool_call.begin":
                ident=e["tool_call_id"]
                require(ident and ident not in tool_ids,"duplicate tool ID")
                tool_ids[ident]=False
            if key=="response.tool_call.done":
                ident=e["tool_call_id"]
                # A model may finish with an invalid tool. Preserve that event
                # and its error for comparison, never credit or execute it.
                require(tool_ids.get(ident) is False and k==len(commits) and k<len(sent),
                        "reordered tool")
                tool_ids[ident]=True
                calls.append(dict(at_s=round(tm,4),unit=k,id=ident,call=e.get("call"),error=e.get("error"),
                                  valid=bool(e.get("call") and not e.get("error"))))
                if reply:
                    # Real upstream protocol, deterministic synthetic acknowledgement.
                    # Every send shares one lock. A result never overtakes media already sent.
                    frame=dict(type="input.tool_result",tool_call_id=ident,
                               content='{"simulated":true,"executed":false}')
                    send(json.dumps(frame,separators=(",",":")),("result",ident))
            if key.startswith(("response.tool_call.","response.spoken.")) or key.startswith("response.think.") or key=="response.unit.committed":
                fields={f:e[f] for f in ("type","unit_index","tool_call_id","steps","full_text","call","error") if f in e}
                output.append(fields)
                digest.update(json.dumps(fields,sort_keys=True).encode()+b"\n")
        require(not errors and len(sent)==len(commits)==len(metrics)==len(msgs),"incomplete replay")
        lag_ms=[round((c-s)*1000,1) for c,s in zip(commits,sent)]
        opportunities_ms=[round((commits[i-1]-s)*1000,1) for i,s in enumerate(sent) if i]
        return dict(output=output,timing=timing,order=order,calls=calls,unfinished=[k for k,v in tool_ids.items() if not v],
                    commits=len(commits),output_digest=digest.hexdigest(),
                    send_late_ms=[round((s-i)*1000,1) for i,s in enumerate(sent)],
                    commit_latency_ms=lag_ms,previous_commit_minus_next_send_ms=opportunities_ms,
                    backend_wall_ms=[round(m[3],2) for m in metrics],
                    av_submit_lead_ms=[round(m[1],2) if m[1]!=None else None for m in metrics],
                    kv=[m[2] for m in metrics],metric_indices=[m[0] for m in metrics])
    finally:
        stop.set()
        thread.join(timeout=3)

def run(args):
    import psutil,requests,websocket
    policy,msgs=media(args)
    require(not any(c.laddr.port==8066 and c.status==psutil.CONN_ESTABLISHED
        for c in psutil.net_connections("tcp") if c.laddr),"active client")
    live=requests.get("http://127.0.0.1:19095/live",timeout=6).json()
    require(live["status"]=="ok" and live["sessions"]==0 and not live.get("stalled"),"busy backend")
    ws=websocket.create_connection("ws://127.0.0.1:8066/v1/realtime?mode=omni",
        suppress_origin=True,timeout=360,http_no_proxy=["127.0.0.1"])
    try:
        require(json.loads(ws.recv())["type"]=="session.queue_done","gateway busy")
        init=now()
        ws.send(json.dumps(dict(type="session.init",payload=policy)))
        while True:
            e=json.loads(ws.recv())
            require(e["type"] not in ("session.closed","session.error","error"),"init failed")
            if e["type"]=="session.created":
                cfg=e["session_config"]
                require(cfg["input_mode"]=="omni" and cfg["generate_audio"] is False,"unexpected mode")
                break
        init_s=now()-init
        ws.settimeout(40)
        val=replay(ws,msgs,not args.no_reply,args.expect_pipeline)
        val["init_s"]=round(init_s,3)
        val["config"]=vars(args)
        print(json.dumps(val,ensure_ascii=True))
    finally:
        try:
            if ws.connected: ws.send('{"type":"session.close"}')
        finally: ws.close()

def offline(args):
    # Replay the measured frontend event trace exactly as recorded, without a socket.
    name="v2deskbudget" if args.cycle else "v2mergeddesk" if args.desktop else "v2pipefps"
    folder=BASE/"results"/name
    s=json.loads((folder/"sessions.jsonl").read_text("utf-8").splitlines()[0])
    args.desktop=s["policy"]=="desktop-policy.json"
    args.budgets=s.get("ns_budgets")
    args.silent=s["silent"]; args.repeat=s.get("repeat_every",0); args.seconds=len(s["units"])
    _,msgs=media(args)
    items=[json.loads(row) for row in (folder/"0.jsonl").read_text("utf-8").splitlines()]
    trace=iter(items)
    class FixtureSocket:
        def __init__(self):
            self.t=now(); self.acks=[]
        def send(self,msg):
            e=json.loads(msg)
            if e["type"]=="input.tool_result":
                require(json.loads(e["content"])["executed"] is False,"bad ack")
                self.acks.append(e["tool_call_id"])
            else: require(e["type"]=="input.append","unexpected upstream event")
        def recv(self):
            row=next(trace)
            time.sleep(max(0,self.t+row["t"]-s["input_start"]-now()))
            return json.dumps(row["event"])
        def shutdown(self): pass
    fake=FixtureSocket()
    val=replay(fake,msgs,True,not args.cycle)
    require(len(fake.acks)==len(s["calls"]) and vals_match(val["calls"],s["calls"]),"offline mismatch")
    if not args.desktop:
        require(val["order"][2:5]==[("av",2),("result","tc_000001"),("av",3)],
                "result advanced ahead of in-flight next frame")
    print(json.dumps(dict(offline=name,**val)))

def vals_match(a,b):
    return [(x["unit"],x["call"]) for x in a]==[(x["unit"],x["call"]) for x in b]

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--run",action="store_true",help="Explicitly opt into loopback WS inference")
    mode.add_argument("--self-test",action="store_true",help="Replay saved trace without networking")
    p.add_argument("--text",action="store_true",help="Use translate.json with no tools")
    p.add_argument("--native-schedule", action="store_true", help="Keep the scheduling field from the saved policy")
    p.add_argument("--desktop",action="store_true")
    p.add_argument("--cycle",action="store_true",help="Rotate through six local frame fixtures")
    p.add_argument("--silent",type=int,default=0)
    p.add_argument("--seconds",type=int,default=8)
    p.add_argument("--repeat",type=int,default=0)
    p.add_argument("--budgets",nargs=2,type=int)
    p.add_argument("--no-reply",action="store_true")
    p.add_argument("--expect-pipeline",action="store_true")
    args=p.parse_args()
    if args.text and (args.desktop or not args.run): p.error("--text requires --run without --desktop")
    (run if args.run else offline)(args)
