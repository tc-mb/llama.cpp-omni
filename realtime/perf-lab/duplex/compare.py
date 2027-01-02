"""Compare two 1 Hz replays. Tool replay uses recorded frames, never a live DOM."""
from pathlib import Path
import sys,json,statistics as st,hashlib
from math import ceil

def read(path):
    d=json.loads(Path(path).read_text(encoding="utf-8-sig"))
    assert d["commits"]==d["config"]["seconds"]==len(d["commit_latency_ms"])==len(d["kv"])
    assert d["metric_indices"]==list(range(d["commits"]))
    assert not d["unfinished"] and all(x>=0 for x in d["av_submit_lead_ms"])
    assert [k for what,k in d["order"] if what=="av"]==list(range(d["commits"]))
    if not d["config"]["no_reply"]:
        assert [k for what,k in d["order"] if what=="result"]==[c["id"] for c in d["calls"]]
    assert [j for ev,j,t in d["timing"] if ev=="response.tool_call.done"]==[c["unit"] for c in d["calls"]]
    digest=hashlib.sha256()
    for e in d["output"]:digest.update(json.dumps(e,sort_keys=True).encode()+b"\n")
    assert d["output_digest"]==digest.hexdigest()
    return d
def spoken(d):
    return "".join(s.get("text","") for ev in d["output"] if ev["type"]=="response.spoken.delta" for s in ev.get("steps",[]))
def tools(d):
    return [(c["unit"],c["call"]) for c in d["calls"]]
def stats(d):
    frames=d["commit_latency_ms"]
    def times(ev):return [t for e,j,t in d["timing"] if e==ev]
    done=times("response.tool_call.done")
    begin=times("response.tool_call.begin")
    token=times("response.spoken.delta")
    return dict(median=round(st.median(frames),2),p95=sorted(frames)[ceil(len(frames)*.95)-1],
       worst=max(frames),late=sum(t>1000 for t in frames),frames=len(frames),
       done=[round(x) for x in done],begin=[round(x) for x in begin],
       voice=round(token[0]) if token else None,init=d["init_s"],digest=d["output_digest"][:10])
def compare(a,b):
    def config(x):
        return {k:v for k,v in x["config"].items() if k!="hold_like"}
    assert config(a)==config(b),"input settings changed"
    checks={k:a.get(k)==b.get(k) for k in ("output","kv","order","proxy_matches","simulated_screen_stages")}
    checks.update(text=spoken(a)==spoken(b),tools=tools(a)==tools(b))
    return [k for k,same in checks.items() if not same]
if __name__=="__main__":
    for name in sys.argv[1:]:
        p=Path(name)
        a,b=(read(p.with_name("ref"+p.name[p.name.index("_")+1:])),read(p))
        diff=compare(a,b)
        print(p.stem,*[(s["late"],s["worst"],s["done"],s["voice"],s["digest"]) for s in (stats(a),stats(b))],diff)
        if "tools" in diff or "text" in diff: print("changed:",spoken(b),tools(b))
