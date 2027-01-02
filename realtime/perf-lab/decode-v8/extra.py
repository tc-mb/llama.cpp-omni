"""Additional offline MiniWoB fixtures. Never performs OS actions or writes files.
Use Windows Python -B. Only --run connects to the local realtime endpoint.
"""
import argparse, array, base64, hashlib, importlib.util, json, os, sys, wave
from pathlib import Path
sys.dont_write_bytecode=True
def drive(letter):
    return Path(letter+":/" if os.name=="nt" else "/mnt/"+letter.lower())
FULL=Path(os.environ.get('OMNI_CUA_FULL',str(Path.home()/'minicpm-cua/outputs/full')))
LAB=drive("D")/"llama-omni-models/perf-lab"
spec=importlib.util.spec_from_file_location("local_v3_check",LAB/"decode-v8/observe.py")
v3=importlib.util.module_from_spec(spec)
spec.loader.exec_module(v3)
check=v3.require
base_replay=v3.replay

def read(p):
    return json.loads(p.read_text("utf-8-sig"))

class Fixture:
    def __init__(self,a):
        self.case=a.case
        self.pending=[]
        self.wire_order=[]
        self.barriers={}
        if a.hold_like:
            # Reproduce the original result/frame order, using only fresh model calls.
            check(a.run and not a.text,"--hold-like is for live simulated tools only")
            ref=read(Path(a.hold_like))
            check(ref["config"]["case"]==a.case and not ref["config"]["text"],"incompatible trace")
            n=0
            for event,x in ref["order"]:
                if event=="av": n+=1
                elif event=="result": self.barriers[x]=n
        self.row=r=read(FULL/"cases"/(a.case+".json"))
        self.text=a.text
        self.n=len(r["actions"])
        self.stage=0
        self.frames=[]
        self.accept=[]
        self.waiting={}
        check(r["hit"] and r["result"]["reward"]==1,"missing recorded sandbox reward")
        self.img=[]
        for i in range(self.n+1):
            raw=(FULL/"cases"/f"{a.case}-{i}.jpg").read_bytes()
            if not i: check(hashlib.sha256(raw).hexdigest()==r["initial_hash"],"unexpected initial screen")
            self.img.append(base64.b64encode(raw).decode())
        wav=FULL/"media"/(r["task"]+".wav")
        h=hashlib.sha256(wav.read_bytes()).hexdigest()
        check(h+"  media/"+wav.name in (FULL/"SHA256SUMS").read_text("utf-8").splitlines(),"unexpected audio")
        with wave.open(str(wav),"rb") as f:
            check((f.getnchannels(),f.getsampwidth(),f.getframerate())==(1,2,16000) and sys.byteorder=="little","audio mismatch")
            src=array.array("h",f.readframes(f.getnframes()))
        self.wave=array.array("f",(x/32768 for x in src))
        check(abs(len(self.wave)/16000-r["voice"])<1e-5,"bad duration")

    def media(self,a):
        p=read(LAB/"fixtures/translate.json" if a.text else FULL/"fullpolicy.json")
        p.update(use_tts=False,generate_audio=False)
        check(p["fc_duplex"] and len(p["system"]["tools"])==(0 if a.text else 6),"unexpected policy")
        if a.budgets:
            for k,n in zip(("listening","speaking"),a.budgets):
                check(1<=n<=48,"budget range")
                p["config"].setdefault("unit_policy",{})["non_spoken_budgets_while_"+k]=[n]
        pcm=array.array("f",[0.0])*(a.seconds*16000)
        i=a.silent*16000+2400
        check(a.silent>=0 and i+len(self.wave)<=len(pcm),"increase --seconds")
        pcm[i:i+len(self.wave)]=self.wave
        return p,[json.dumps(dict(type="input.append",input=dict(input_id="sample"+str(j),
            sample_rate=16000,video_frames=["__fixture_jpeg__"],
            audio_base64=base64.b64encode(pcm[j*16000:(j+1)*16000]).decode())),separators=(",",":"))
            for j in range(a.seconds)]

    def matches(self,call):
        # Screen-space proxy only, never a DOM reward. 640x840 screenshots, original normalized coordinates.
        if self.text or self.stage>=self.n or call.get("name")!=self.row["actions"][self.stage]["name"]: return False
        a=call.get("arguments",{})
        if isinstance(a,str):
            try: a=json.loads(a)
            except ValueError: return False
        if not isinstance(a,dict): return False
        if call["name"]=="type_text": return a.get("text")=="3"
        coords=("x","y","x2","y2") if call["name"]=="drag" else ("x","y")
        if not all(type(a.get(k)) is int and 0<=a[k]<=1000 for k in coords): return False
        x,y=a["x"]*.64,a["y"]*.84
        if self.case=="F127":
            return 56<=x<=228 and 632<=y<=732 if self.stage==0 else 240<=x<=620 and 632<=y<=756
        if self.case=="F051":
            return 212<=x<=372 and 412<=y<=572 and 212<=a["x2"]*.64<=372 and a["y2"]*.84<=388
        if self.stage==0:
            return (x-292)**2+(y-532)**2<=58**2 and a["x2"]<a["x"]
        return 128<=x<=512 and y>=736

    def recv(self):
        raw=self.ws.recv()
        ev=json.loads(raw)
        if ev["type"]=="response.tool_call.done":
            check(not self.text,"tool generated without tool definitions")
            self.waiting[ev["tool_call_id"]]={} if ev.get("error") else (ev.get("call") or {})
        return raw

    def send(self,raw):
        # check.py serializes both sends under the same lock. No screenshot transition
        # before the result, no state advance for an unmatched action.
        if '"__fixture_jpeg__"' in raw:
            raw=raw.replace('"__fixture_jpeg__"','"'+self.img[self.stage]+'"')
            self.wire_order.append(("av",len(self.frames)))
            self.frames.append(self.stage)
        else:
            ev=json.loads(raw)
            check(ev["type"]=="input.tool_result","unknown incoming event")
            ident=ev["tool_call_id"]
            if self.barriers.get(ident,0)>len(self.frames):
                self.pending.append(raw)
                return
            self.wire_order.append(("result",ident))
            good=self.matches(self.waiting.pop(ev["tool_call_id"]))
            self.accept.append(good)
            if good: self.stage+=1
            ev["content"]=json.dumps(dict(simulated=True,executed=False,screen_changed=good))
            raw=json.dumps(ev)
        self.ws.send(raw)
        while self.pending and self.barriers.get(json.loads(self.pending[0])["tool_call_id"],0)<=len(self.frames):
            self.send(self.pending.pop(0))

    def shutdown(self):
        self.ws.shutdown()

    def replay(self,ws,msgs,reply,expect):
        self.ws=ws
        out=base_replay(self,msgs,reply,expect)
        check(not self.pending,"results were not all sent")
        out["request_order"]=out["order"]
        out["order"]=self.wire_order
        out.update(benchmark=self.row["task"],source_instruction=self.row["instruction"],
            recorded_original_reward=self.row["result"]["reward"],actual_reward=None,
            simulated_screen_stages=self.frames,proxy_matches=self.accept,
            spoken="".join(s.get("text","") for e in out["output"] if e["type"]=="response.spoken.delta" for s in e.get("steps",[])))
        return out

    def selftest(self,a):
        class Fake:
            def recv(self): return self.response
            def send(self,s):
                event=json.loads(s)
                if event["type"]=="input.append": self.frame=event["input"]["video_frames"][0]
                else: check(json.loads(event["content"])["executed"] is False,"real action")
        p,msgs=self.media(a)
        self.ws=Fake()
        self.send(msgs[0])
        check(self.ws.frame==self.img[0],"first frame")
        check(not self.matches({"name":"unexpected","arguments":{}}),"accepted unrelated action")
        if not a.text:
            for i,act in enumerate(self.row["actions"]):
                self.ws.response=json.dumps(dict(type="response.tool_call.done",tool_call_id=str(i),
                    call=dict(name=act["name"],arguments=act["args"])))
                self.recv()
                self.send(json.dumps(dict(type="input.tool_result",tool_call_id=str(i))))
                self.send(msgs[i+1])
                check(self.ws.frame==self.img[i+1] and self.accept[-1],"bad simulated state transition")
        print(json.dumps(dict(offline=a.case,task=self.row["task"],audio_s=self.row["voice"],
            tools=len(p["system"]["tools"]),seconds=len(msgs),instruction=self.row["instruction"],
            historical_actions=[x["name"] for x in self.row["actions"]],simulated_stages=self.frames)))

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case",choices=["F051","F127","F048"])
    ap.add_argument("--text",action="store_true",help="Existing no-tools Chinese translation prompt")
    ap.add_argument("--seconds",type=int)
    ap.add_argument("--silent",type=int,default=0)
    ap.add_argument("--budgets",nargs=2,type=int)
    ap.add_argument("--expect-pipeline",action="store_true")
    ap.add_argument("--hold-like",help="Hold simulated results until the reference has sent the corresponding frames")
    ap.add_argument("--run",action="store_true",help="Explicitly start a gateway test session")
    a=ap.parse_args()
    a.no_reply=False
    if not a.seconds: a.seconds=(12 if a.case=="F127" else 9)+a.silent
    f=Fixture(a)
    if not a.run: f.selftest(a)
    else:
        v3.media=f.media
        v3.replay=f.replay
        v3.run(a)
