"""Measure via the live gateway. Does not dispatch model actions."""
from argparse import ArgumentParser, Namespace
import json
from pathlib import Path
import sys
import time
import subprocess

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"reaction"))
import run as reaction
from run import check

parser=ArgumentParser(description=__doc__)
parser.add_argument("case",choices=["short","text","desk","green","red","idle","static","late"])
parser.add_argument("--run",action="store_true")
parser.add_argument("--pipeline",action="store_true")
parser.add_argument("--limit", type=int, help="Per-session diagnostic only. Restrict non-spoken steps on the text task or while speaking on green.")
cli=parser.parse_args()
a=Namespace(case=cli.case, run=cli.run, expect_pipeline=cli.pipeline, no_reply=True,
            silent=0, repeat=0, cycle=False, desktop=False, text=False, budgets=None,
            native_schedule=False,seconds=4)
if cli.case in ("green","red"):
    a.mode="card"
    a.trial=1 if cli.case=="green" else 2
    a.seconds=reaction.design(a.trial)["seconds"]
    check.media=reaction.media
elif cli.case=="static":
    a.desktop=True
    a.silent=5
    a.seconds=14
elif cli.case=="late":
    a.silent=5
    a.seconds=10
elif cli.case=="text":
    a.seconds=8
    a.text=True
    a.no_reply=False
elif cli.case=="idle":
    a.seconds=5
    a.cycle=True
    orig=check.media
    def silence(arg):
        import base64
        p,msgs=orig(arg)
        def convert(s):
            d=json.loads(s)
            d["input"]["audio_base64"]=base64.b64encode(bytes(64000)).decode()
            return json.dumps(d,separators=(",",":"))
        return p,list(map(convert,msgs))
    check.media=silence
elif cli.case=="desk":
    a.desktop=a.cycle=True
    a.silent=3
    a.repeat=7
    a.seconds=16

if cli.limit is not None:
    check.require(1<=cli.limit<=25 and cli.case in ("text","green"),"Invalid diagnostic")
    if cli.case=="text":
        a.budgets=[cli.limit,cli.limit]
    else:
        get_media=check.media
        def limited(arg):
            import hashlib
            p,msgs=get_media(arg)
            p["config"].setdefault("unit_policy",{})["non_spoken_budgets_while_speaking"]=[cli.limit]
            arg.policy_hash=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()
            arg.budgets=[45,cli.limit]
            return p,msgs
        check.media=limited

original=check.replay
def timed(ws,msgs,reply,expect):
    metrics=[]
    class Tap:
        def __getattr__(self,k):
            return getattr(ws,k)
        def recv(self):
            raw=ws.recv()
            if '"response.unit.metrics"' in raw:
                e=json.loads(raw)
                metrics.append({k:e[k] for k in ("unit_index","wall_clock_ms","queue_wait_ms","prefill_submit_ms",
                       "generate_ms","non_spoken_steps","vision_slices","vision_tokens","kv_cache_length","n_tts_tokens","av_submit_lead_ms") if k in e})
            return raw
    ts=time.time()
    result=original(Tap(),msgs,reply,expect)
    check.require(len(msgs)==len(metrics),"lost metrics")
    result.update(unit_metrics=metrics,epoch_s=ts)
    return result
check.replay=timed
if cli.run:
    free,use=map(int,subprocess.check_output(["nvidia-smi","--query-gpu=memory.free,utilization.gpu",
                       "--format=csv,noheader,nounits"],text=True).split(","))
    check.require(free>480 and use<60,"Busy GPU or too little headroom")
    check.run(a)
else:
    p,msgs=check.media(a)
    print(len(msgs),len(p["system"]["tools"]),p["generate_audio"],p["use_tts"])
