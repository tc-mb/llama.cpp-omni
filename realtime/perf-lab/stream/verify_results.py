"""Verify saved WS results and summarize the optional sparse-kernel trial."""
from pathlib import Path
import csv,json,statistics,hashlib
from metrics import summarize

base=Path(__file__).resolve().parent/'results'
def load(name):
    return json.loads((base/(name+'.json')).read_text(encoding="utf-8-sig"))
def check(name):
    d=load(name)
    assert d["commits"]==len(d["kv"])==len(d["backend_wall_ms"])
    assert all(t>0 for t in d["kv"])
    digest=hashlib.sha256()
    for ev in d["output"]:
        digest.update(json.dumps(ev,sort_keys=True).encode()+b"\n")
    assert digest.hexdigest()==d["output_digest"]
    if d["config"].get("expect_pipeline"):
        assert d["metric_indices"]==list(range(d["commits"]))
        assert all(t>=0 for t in d["av_submit_lead_ms"])
    if not d["config"]["no_reply"]:
        assert [k for what,k in d["order"] if what=="result"]==[c["id"] for c in d["calls"]]
    print(summarize(base/(name+'.json')))
    return d
def compare(reference,variants):
    r=load(reference)
    for tag in variants:
        v=check(tag)
        for key in ["kv","output","order"]:
            assert r[key]==v[key],(tag,key)
def sparse(tags):
    prefill=[float(row["ms"]) for row in csv.DictReader((base/"prefill.csv").open())
             if row["replay"] in tags and row["n"]=="84"]
    times=[t for tag in tags for t in load(tag)["commit_latency_ms"]]
    calls=[t for tag in tags for ev,_,t in load(tag)["timing"] if ev=="response.tool_call.done"]
    print(tags,"N",len(times),"prefill",len(prefill),statistics.median(prefill),
          "commit",statistics.median(times),"done",len(calls),statistics.median(calls),
          "over 1s",sum(t>1000 for t in times))
if __name__=="__main__":
    compare("refshort",["Cshort","Cmiss","dailyCold","dailyWarm"])
    compare("refcycle",["Ccycle","Cmatch","Coff","NScycle","NSmatch"])
    compare("v2long",["v2long","NSlong","SLlong","dailyLong","dailySecond"])
    assert check("dailyReply")["calls"]
    t=check("dailyText")
    assert not t["calls"]
    spoken="".join(s.get("text","") for ev in t["output"] if ev["type"]=="response.spoken.delta" for s in ev.get("steps",[]))
    assert spoken.strip()
    fast=check("dailyTextFast")
    assert not fast["calls"]
    assert spoken=="".join(s.get("text","") for ev in fast["output"] if ev["type"]=="response.spoken.delta" for s in ev.get("steps",[]))
    print("Text:",spoken)
    assert load("Bshort")["calls"][0]["call"]!=load("refshort")["calls"][0]["call"]
    sparse(["NScycle","NSmatch","NSlong"])
    sparse(["Ccycle","Cmatch","SLlong"])
