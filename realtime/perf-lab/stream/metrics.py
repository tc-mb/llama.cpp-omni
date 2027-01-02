"""Summarize independent 1 Hz WS replays. No network calls."""
from pathlib import Path
from statistics import median,mean
from math import ceil
import json,sys
def stats(xs):
    return [round(t,1) for t in (median(xs),sorted(xs)[ceil(.95*len(xs))-1],max(xs))] if xs else []
def summarize(path):
    v=json.loads(Path(path).read_text(encoding="utf-8-sig"))
    assert len(v["commit_latency_ms"])==v["commits"]==v["config"]["seconds"]
    assert [k for what,k in v["order"] if what=="av"]==list(range(v["commits"]))
    assert not v["unfinished"]
    frames=v["commit_latency_ms"]
    calls=[(j,t) for ev,j,t in v["timing"] if ev=="response.tool_call.done"]
    assert [j for j,_ in calls]==[c["unit"] for c in v["calls"]]
    ids={j for j,_ in calls}
    after={j+1 for j in ids if j+1<len(frames)}
    tokens=[(i,t) for ev,i,t in v["timing"] if ev=="response.tool_call.delta"]
    spans=[[t for j,t in tokens if j==k] for k in sorted(ids)]
    rates=[(len(g)-1)*1000/(g[-1]-g[0]) for g in spans if len(g)>1 and g[-1]>g[0]]
    return dict(name=Path(path).stem,init_s=v.get('init_s'),n=len(frames),commit=stats(frames),
        over=sum(x>1000 for x in frames),late_sends=max(v["send_late_ms"]),
        done=stats([t for j,t in calls]),done_frame=stats([frames[j] for j in ids]),
        next_frame=stats([frames[j] for j in after]),first_done_s=v["calls"][0]["at_s"] if calls else None,
        delta_rate=stats(rates),digest=v["output_digest"][:12],last_kv=v["kv"][-1])
if __name__=="__main__":
    for path in sys.argv[1:]:
        print(json.dumps(summarize(path),ensure_ascii=False))
