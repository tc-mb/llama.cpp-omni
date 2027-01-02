"""Read-only GPU diagnosis: NVTX -> runtime API -> CUDA kernel -> SM89 SASS."""
import collections
import hashlib
import pathlib
import re
import sqlite3
import statistics
import subprocess

root = pathlib.Path.home() / "minicpm55"
trace = root / "perf-nsys/v2nsight.sqlite"
cuda = root / "perf-cutlass/libggml-cuda.so.0"
db = sqlite3.connect(trace.as_uri() + "?mode=ro", uri=True)
names = dict(db.execute("select id,value from StringIds"))
calls = list(db.execute("""
    select globalTid,start,end,text from NVTX_EVENTS where text like 'decode/%'
    and globalTid in (select globalTid from NVTX_EVENTS where text='decode/embd/81')
    order by start"""))
by_tid = collections.defaultdict(list)
for i, (tid, begin, end, tag) in enumerate(calls):
    by_tid[tid].append(i)
cpu = collections.Counter()
sync = {}
api = {}
for tid, idxs in by_tid.items():
    p = 0
    for s,e,n,corr in db.execute("""
            select start,end,nameId,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME
            where globalTid=? order by start""", (tid,)):
        while p+1 < len(idxs) and s >= calls[idxs[p+1]][1]:
            p += 1
        i = idxs[p]
        if calls[i][1] <= s < calls[i][2]:
            api[corr] = i
        elif calls[i][2] <= s < calls[i][2]+100_000_000 and "Synchronize" in names[n]:
            sync.setdefault(i, (e-calls[i][1])/1e6)
    for s,e in db.execute("""
            select start,end from NVTX_EVENTS where globalTid=? and text like 'graph/CPU/%'""", (tid,)):
        for i in idxs:
            if calls[i][1] <= s < calls[i][2]:
                cpu[i] += (e-s)/1e6
                break

by_call = collections.defaultdict(list)
decode_grid = collections.Counter()
decode_grid_count = collections.Counter()
wanted = set()
for s,e,n,m,d,x,y,z,corr,graph in db.execute("""
        select start,end,shortName,mangledName,demangledName,gridX,gridY,gridZ,correlationId,graphId
        from CUPTI_ACTIVITY_KIND_KERNEL order by start"""):
    if corr not in api:
        continue
    m = names.get(m,"")
    op = names[n]
    if op in {"cpm_top8","minicpm_mmq","mul_mat_vec_q_moe","mul_mat_vec_q","mul_mat_q",
              "gated_delta_net_cuda","minicpm_topk8","flash_attn_ext_vec","flash_attn_ext_f16"}:
        wanted.add(m)
    label = op
    if op == "minicpm_mmq":
        label += f".Q{4 if 'type12E' in m else 6}_K.W{m.split('ELi')[1].split('E')[0]}"
        label += ".gate/up" if x == 4 else ".down"
    if op == "cpm_top8":
        label += ".Q4_K" if "ILb1" in m else ".Q6_K"
        label += ".gate+up" if x == 128 else ".down"
    if op == "mul_mat_vec_q" and x == 248168:
        label += ".vocab248168"
    if op == "mul_mat_vec_q" and calls[api[corr]][3] == "decode/tokens/1":
        decode_grid[(x,m)] += e-s
        decode_grid_count[(x,m)] += 1
    if op == "mul_mat_vec_q_moe":
        label += ".Q4_K" if "type12E" in m else ".Q6_K"
    by_call[api[corr]].append((s,e,label,m,graph))


def inspect(binary, symbols):
    # cuobjdump warns once per unrelated cubin. Verify completeness independently.
    proc = subprocess.Popen(["/usr/local/cuda-12.8/bin/cuobjdump", "--dump-sass", "--function",
                             ",".join(sorted(symbols)), str(binary)], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True)
    codes = {}
    function = None
    for line in proc.stdout:
        if "Function :" in line:
            function = line.split()[-1]
            codes[function] = collections.Counter()
        if function and any(x in line for x in ("IMMA.","HMMA.","IDP.4A")):
            for opcode in re.findall(r"\b(?:[IH]MMA|IDP\.4A)[.A-Z0-9]*", line):
                codes[function][opcode] += 1
    if proc.wait() != 0 or symbols - set(codes):
        raise RuntimeError(f"Unmatched SASS for {binary}: {symbols - set(codes)}")
    return codes


codes = inspect(cuda, wanted)
print("DB",trace)
print("Deployment library",cuda,hashlib.sha256(cuda.read_bytes()).hexdigest())
for obj, label in [("perf-kernels/mmq.cu.o","minicpm_mmq"),("perf-cutlass/cpm.cu.o","cpm_top8")]:
    subset = {m for m in wanted if label in m}
    binary = root / obj
    obj_codes = inspect(binary, subset)
    if any(obj_codes[symbol] != codes[symbol] for symbol in subset):
        raise RuntimeError("Object counts differ from linked binary")
    print(obj,"verified",len(subset),"active templates",hashlib.sha256(binary.read_bytes()).hexdigest())

for tag in sorted({r[3] for r in calls}):
    indices = [i for i,c in enumerate(calls) if c[3] == tag]
    n = len(indices)
    avg_ms = collections.Counter()
    count = collections.Counter()
    labels = collections.defaultdict(set)
    total = graph_nodes = 0
    for i in indices:
        for s,e,label,m,graph in by_call[i]:
            opcodes = ",".join(sorted(codes[m])) or "no IMMA/HMMA/DP4A" if m in codes else "not inspected"
            labels[label].add(opcodes)
            avg_ms[label] += (e-s)/1e6/n
            count[label] += 1
            graph_nodes += int(bool(graph))
            total += 1
    gpu = sum(avg_ms.values())
    print(f"\n{tag} n={n}, avg total kernel sum={gpu:.3f}ms, graph nodes={graph_nodes}/{total}")
    print("median wall through first same-thread post-decode sync=%.3fms n=%d; avg CPU subgraphs=%.3fms" %
          (statistics.median(sync[i] for i in indices if i in sync),
           sum(i in sync for i in indices),statistics.mean(cpu[i] for i in indices)))
    print("kernel                                  n/call       ms    GPU%    deployment SASS")
    for label,value in avg_ms.most_common():
        print(f"{label:38} {count[label]/n:7.2f} {value:8.3f} {100*value/gpu:7.2f}   {'; '.join(sorted(labels[label]))}")
print("\nSingle-token mul_mat_vec_q dispatches by gridX / template")
nd = sum(c[3] == "decode/tokens/1" for c in calls)
for (x,m),t in decode_grid.most_common():
    print(f"gridX={x:6}  n={decode_grid_count[x,m]/nd:4.1f}  mean_ms={t/1e6/nd:5.3f}  {m}")
print("\nSM89 static opcodes per compiled kernel, not dynamic instruction counts")
for m in sorted(codes):
    print(m,dict(codes[m]))
