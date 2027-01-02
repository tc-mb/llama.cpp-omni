"""Reconcile Nsight host/device activities by frame. No access to the model."""
import csv
from itertools import groupby
from pathlib import Path

root=Path(__file__).resolve().parent/"results"
def read(path):
    with (root/path).open(encoding="utf8") as f:return list(csv.DictReader(f))


def split(stream):
    batch=[]
    for r in stream:
        if r["tag"].startswith("decode/embd/"):
            if batch:yield batch
            batch=[]
        batch.append(r)
    if batch:yield batch


def main():
    stages=read("ns_stages.csv")
    calls=read("cuda/calls.csv")
    on=[s for s in stages if s["run"].startswith("ns_")]
    frames=list(split(calls))
    assert len(frames)==len(on) and len(frames)>0
    results=[]
    for s,rows in zip(on,frames):
        first=rows[0]
        assert first['tag']=='decode/embd/'+s['pre_n']
        assert len({r['globalTid'] for r in rows})==1
        def total(key):return round(sum(float(r[key]) for r in rows),3)
        end=max(int(r['start_ns'])+float(r['until_gpu_end_ms'])*1e6 for r in rows)
        span=(end-int(first['start_ns']))/1e6
        next_start=(int(rows[1]['start_ns'])-int(first['start_ns']))/1e6
        gap=next_start-float(first["until_gpu_end_ms"])
        result=dict(run=s['run'],frame=s['frame'],client=float(s['client']),batches=len(rows),
                    single=sum(r["tag"]=="decode/tokens/1" for r in rows),
                    sizes=" ".join(r["tag"].rsplit('/',1)[1] for r in rows[1:]),
                    llm_span=round(span,3),cpu_graph=total("cpu_graph_ms"),
                    gpu_kernel_sum=total("kernel_ms"),cpu_gpu_overlap=total("cpu_any_gpu_overlap_ms"),
                    pre_last_gpu=float(first["until_gpu_end_ms"]),first_token_start=round(next_start,3),
                    pre_gap=round(gap,3),sync_in_decode=total("api_sync_ms"),
                    h2d_mib=round(total("h2d_bytes")/2**20,3),d2h_mib=round(total("d2h_bytes")/2**20,3))
        results.append(result)
        if s["done"] or float(s["client"])>1000:print(result)
    with (root/'cuda/frames.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print('frames',len(results),'first decode host starts before prefill GPU finishes',
          sum(r['pre_gap'] < -0.05 for r in results),'min gap ms', min(r['pre_gap'] for r in results))
    for k,v in groupby(results,lambda r:r['run']):
        subset=list(v)
        print(k,'CPU graph total, kernel sum, CPU GPU overlap, ms',
              *(round(sum(r[col] for r in subset),2) for col in ("cpu_graph","gpu_kernel_sum","cpu_gpu_overlap")))


if __name__=='__main__':
    main()
