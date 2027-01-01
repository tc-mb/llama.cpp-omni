"""Read a completed Nsight Systems SQLite export, one single-token decode at a time.
Uses the MiniCPM marks.so NVTX names and one GPU. Standard library only.
All times in CSV are ms except start_ns. See README.md for attribution limits.
"""
import argparse
import csv
import sqlite3
import statistics as st
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path

MS = 1_000_000
CU = "CUPTI_ACTIVITY_KIND_"


def union(intervals):
    out = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1] = out[-1][0], max(out[-1][1], b)
        else:
            out.append((a, b))
    return out


def duration(ranges):
    return sum(y-x for x, y in ranges) / MS


def intersect(x, y):
    i = j = 0
    total = 0
    while i < len(x) and j < len(y):
        total += max(0, min(x[i][1], y[j][1]) - max(x[i][0], y[j][0]))
        if x[i][1] < y[j][1]:
            i += 1
        else:
            j += 1
    return total / MS


def read(db, args):
    names = dict(db.execute("SELECT id,value FROM StringIds"))
    frames, calls, starts = {}, [], defaultdict(list)
    active_run = {}
    for a,b,tid,tag in db.execute("SELECT start,end,globalTid,text FROM NVTX_EVENTS "
                                "WHERE end>start AND text LIKE 'decode/%' ORDER BY start"):
        if tag != "decode/tokens/1":
            active_run.pop(tid, None)
        if tag.startswith("decode/embd/"):
            n = int(tag.split("/")[-1])
            if n == 60:
                frames.pop(tid, None)
            elif (n in args.anchors if args.anchors else 16 <= n <= 128):
                frames[tid] = frames.get(tid, 0) + 1
        if tag == "decode/tokens/1" and (tid in frames or args.all_tokens):
            starts[tid].append((a, len(calls)))
            calls.append((a,b,tid,frames.get(tid,0),active_run.setdefault(tid,len(calls))))
            if args.limit and len(calls) >= args.limit:
                break
    if not calls:
        raise ValueError("No one-token decode after AV. Inspect NVTX names or pass --all-tokens.")
    lo, hi = calls[0][0], max(c[1] for c in calls)
    graphs, apis, own, gpu_all = (defaultdict(list) for _ in range(4))
    links = {}

    def locate(tid, t):
        if tid not in starts:
            return None
        k = bisect_right(starts[tid], (t,len(calls))) - 1
        if k >= 0:
            idx = starts[tid][k][1]
            if t < calls[idx][1]:
                return idx

    for a,b,tid,tag in db.execute("SELECT start,end,globalTid,text FROM NVTX_EVENTS WHERE "
            "start>=? AND start<? AND text LIKE 'graph/%' AND end>start ORDER BY start", (lo, hi)):
        i = locate(tid,a)
        if i is not None:
            graphs[i].append((a,b,tag))
    for a,b,tid,n,c in db.execute("SELECT start,end,globalTid,nameId,correlationId FROM " +
            CU+"RUNTIME WHERE start>=? AND start<? AND end>=start", (lo,hi)):
        i = locate(tid,a)
        if i is None:
            continue
        name = names[n].split("_v")[0]
        apis[i].append((a,b,name))
        if c:
            key = tid>>24, c
            if key in links and links[key] != (i,a):
                raise ValueError("Duplicate runtime correlation " + str(key))
            links[key] = i,a

    pids = {tid>>24 for tid in starts}
    tables = {v for v, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for tab,extra in (("KERNEL","-1,0,shortName,gridX"), ("MEMCPY","copyKind,bytes,0,0"),
                      ("MEMSET","-2,0,0,0")):
        if CU+tab not in tables:
            if tab == "KERNEL":
                raise ValueError("Missing CUDA kernels. Trace CUDA with --cuda-graph-trace=node.")
            continue
        for a,b,p,c,kind,size,name,grid in db.execute(f"SELECT start,end,globalPid,correlationId,{extra} "
                f"FROM {CU+tab} WHERE end>? AND deviceId=? AND end>start", (lo,args.device)):
            pid = p>>24
            if pid not in pids:
                continue
            if a < hi:
                gpu_all[pid].append((a,b))
            link = links.get((pid,c))
            if link:
                i,t = link
                if kind == -1 and names.get(name) == "mul_mat_vec_q" and grid in (128,248168):
                    size = grid
                own[i].append((t,a,b,kind,size))
    for pid in pids:
        ranges = union(gpu_all[pid])
        gpu_all[pid] = ranges, [b for _,b in ranges], [a for a,_ in ranges]
    return calls,graphs,apis,own,gpu_all


def api_time(api, word):
    return duration(union((a,b) for a,b,n in api if word in n))


def analyze(data, args):
    calls,graphs,apis,own,gpu_all = data
    tokens,rows = [],[]
    for i,(lo,hi,tid,frame,run) in enumerate(calls):
        graph,api,ev = graphs[i],sorted(apis[i]),own[i]
        cpu = union((a,b) for a,b,n in graph if n.startswith("graph/CPU/"))
        cuda = union((a,b) for a,b,n in graph if n.startswith("graph/CUDA"))
        if not cuda or not any(k == -1 for _,a,b,k,z in ev):
            raise ValueError(f"Token {i} lacks CUDA graphs or correlated kernels. Check trace flags/device.")
        ranges, ends, begins = gpu_all[tid>>24]
        busy = [(max(a,lo),min(b,hi)) for a,b in ranges[bisect_right(ends,lo):bisect_left(begins,hi)]]
        cpu_only = duration(cpu) - intersect(cpu,busy)
        wall = (hi-lo)/MS
        transfers = [(t,a,b,k,z) for t,a,b,k,z in ev if k in (1,2)]
        base = dict(token=i, thread=tid & 0xffffff, frame=frame)
        parts = []
        for j,(a,b,n) in enumerate(graph):
            if not n.startswith("graph/CPU/") or n == "graph/CPU/1":
                continue
            if not (0 < j < len(graph)-1 and graph[j-1][2].startswith("graph/CUDA")
                    and graph[j+1][2].startswith("graph/CUDA")):
                raise ValueError(f"Unexpected CPU graph order at token {i} {a}")
            g0,u,_ = graph[j-1]
            v = graph[j+1][0]
            pre = [(x,y,s) for x,y,s in api if u<=x<a]
            post = [(x,y,s) for x,y,s in api if b<=x<v]
            down = [(x,y,z) for t,x,y,k,z in transfers if k==2 and u<=t<a]
            up = [(x,y,z) for t,x,y,k,z in transfers if k==1 and b<=t<v]
            result = [(x,y) for x,y,z in up if z == args.bytes]
            down_end = max((y for x,y,z in down), default=None)
            up_start = min((x for x,y in result), default=None)
            layer = dict(base, layer=len(parts), cpu_ms=(b-a)/MS,
                         gpu_submit_before_ms=(u-g0)/MS, host_before_cpu_ms=(a-u)/MS,
                         host_after_cpu_ms=(v-b)/MS, d2h_sync_ms=api_time(pre,"Synchronize"),
                         h2d_sync_ms=api_time(post,"Synchronize"),
                         d2h_api_ms=api_time(pre,"Memcpy"), h2d_api_ms=api_time(post,"Memcpy"),
                         d2h_count=len(down), h2d_count=len(up), result_count=len(result),
                         d2h_bytes=sum(z for x,y,z in down), h2d_bytes=sum(z for x,y,z in up),
                         d2h_ms=duration(union((x,y) for x,y,z in down)),
                         h2d_ms=duration(union((x,y) for x,y,z in up)),
                         result_ms=duration(union(result)),
                         before_cpu_gap_ms=(a-down_end)/MS if down_end else None,
                         after_cpu_gap_ms=(up_start-b)/MS if up_start else None,
                         d2h_idle_ms=(a-u)/MS-intersect([(u,a)],busy),
                         h2d_idle_ms=(v-b)/MS-intersect([(b,v)],busy))
            layer["handoff_idle_ms"] = layer["d2h_idle_ms"] + layer["h2d_idle_ms"]
            parts.append(layer)
        if len(parts) != args.layers:
            raise ValueError(f"Token {i} has {len(parts)} CPU expert segments, expected {args.layers}. Set --layers.")
        rows.extend(parts)
        evt = union((a,b) for t,a,b,k,z in ev)
        launches = union((a,b) for a,b,n in api if "GraphLaunch" in n)
        token = dict(base, run_start=run, start_ns=lo, host_ms=wall, linked_gpu_ms=duration(evt),
                     tail_ms=max(0,evt[-1][1]-hi)/MS, gpu_ms=duration(busy),
                     cpu_graph_ms=duration(cpu), cpu_only_ms=cpu_only,
                     cpu_gpu_overlap_ms=intersect(cpu,busy), bubble_ms=wall-duration(busy)-cpu_only,
                     gpu_submit_ms=duration(cuda), submit_idle_ms=duration(cuda)-intersect(cuda,busy),
                     graphlaunch_api_ms=duration(launches),
                     graphlaunch_idle_ms=duration(launches)-intersect(launches,busy),
                     graphlaunch_count=sum("GraphLaunch" in n for a,b,n in api),
                     sync_ms=api_time(api,"Synchronize"),
                     start_sync_ms=api_time([r for r in api if r[0]<cuda[0][0]],"Synchronize"),
                     kernels_ms=duration(union((x,y) for t,x,y,k,z in ev if k==-1)),
                     vocab_full_count=sum(1 for t,x,y,k,z in ev if k==-1 and z==248168),
                     vocab_small_count=sum(1 for t,x,y,k,z in ev if k==-1 and z==128),
                     vocab_ms=duration(union((x,y) for t,x,y,k,z in ev if k==-1 and z)),
                     layers=len(parts))
        for k in parts[0]:
            if k in base or k == "layer":
                continue
            token[k] = sum(row[k] for row in parts) if all(row[k] is not None for row in parts) else None
        token["other_idle_ms"] = token["bubble_ms"] - token["handoff_idle_ms"] - token["submit_idle_ms"]
        tokens.append(token)
    return tokens, rows


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=dict.fromkeys(k for r in rows for k in r))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:round(v,7) if isinstance(v,float) else v for k,v in row.items()})


def summary(rows):
    out = []
    for key in rows[0]:
        if key in ("token","thread","frame","start_ns","layer","run_start"):
            continue
        values = sorted(r[key] for r in rows if r[key] is not None)
        if values:
            out.append(dict(metric=key, n=len(values), mean=st.mean(values), median=st.median(values),
                            p95=values[(95*len(values)-1)//100]))
    return out


def run_stats(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['run_start']].append(row)
    for start,group in groups.items():
        first = group[0]
        n = len(group)
        span = max((r["start_ns"]-first["start_ns"])/MS+r["host_ms"]+r["tail_ms"] for r in group)
        yield dict(thread=first["thread"],frame=first["frame"],token_start=start,tokens=n,
                   span_ms=span, internal_tok_s=1000*n/span,
                   mean_start_interval_ms=(group[-1]["start_ns"]-first["start_ns"])/MS/(n-1) if n>1 else None,
                   vocab_full=sum(r["vocab_full_count"] for r in group),
                   vocab_small=sum(r["vocab_small_count"] for r in group))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("db", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--layers", type=int, default=29)
    p.add_argument("--bytes", type=int, default=8192, help="CPU expert result size")
    p.add_argument("--anchors", type=lambda s: set(map(int,s.split(","))))
    p.add_argument("--all-tokens", action="store_true", help="Include initialization")
    args = p.parse_args()
    db = sqlite3.connect(args.db.resolve(strict=True).as_uri()+"?mode=ro&immutable=1",uri=True)
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA temp_store=memory")
    data = read(db, args)
    db.close()
    calls,layers = analyze(data,args)
    args.out.mkdir(exist_ok=True,parents=True)
    write(args.out/"tokens.csv",calls)
    write(args.out/"layers.csv",layers)
    write(args.out/"runs.csv", list(run_stats(calls)))
    groups = defaultdict(list)
    for row in calls:
        groups[row["thread"]].append(row)
    write(args.out/"by_thread.csv",[dict(thread=tid, tokens=len(group),
                **{s["metric"]:s["mean"] for s in summary(group)})
                for tid,group in groups.items()])
    stats = summary(calls)
    write(args.out/"summary.csv",stats)
    write(args.out/"by_layer.csv", [dict(layer=i, **{s["metric"]:s["mean"] for s in
          summary(layers[i::args.layers])}) for i in range(args.layers)])
    print(f"{len(calls)} tokens, {len(layers)} CPU expert segments. nsight times in ms.")
    print("metric                        mean    median       p95")
    for r in stats:
        print(f'{r["metric"]:24s}{r["mean"]:13.4f}{r["median"]:13.4f}{r["p95"]:13.4f}')


if __name__ == "__main__":
    main()
