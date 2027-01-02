"""WSL per-instance tracefs scopes, only the local running model and its worker threads."""
import os,sys,time,signal
from pathlib import Path
import subprocess

pid=int(sys.argv[1])
proc=Path('/proc')/str(pid)
args=(proc/'cmdline').read_bytes().split(b'\0')
assert b'-ngl' in args and args[args.index(b'-ngl')+1]==b'26' and b'19095' in args and (proc/'exe').resolve().name=='llama-omni-server'
libs={p.rsplit('/',1)[-1]:p for line in (proc/'maps').read_text().splitlines() if 'r-xp' in line for p in [line.split()[-1]]}
# Text addresses equal file offsets in this build (verified using readelf).
probes={
'libomni.so':dict(vision='encode_image_with_vision_chunks',audio='audition_audio_encode',fused='duplex_do_prefill_one_fused',prefill='duplex_do_prefill_one',spoken='duplex_decode_unit_o5',other='duplex_decode_non_spoken_o5',sample='fc_next_token'),
'libggml-cpu.so.0.13.1':dict(cpu='ggml_backend_cpu_graph_compute'),
'libggml-cuda.so.0.13.1':dict(gpu='ggml_backend_cuda_graph_compute'),
'libllama.so.0':dict(fwd='llama_decode',logits='llama_get_logits_ith'),
'libcudart.so.12.8.57':dict(stream='cudaStreamSynchronize',copy='cudaMemcpyAsync')}
events=[]
for lib,funcs in probes.items():
    path=libs[lib]
    syms=subprocess.check_output(['/usr/bin/nm','-C','--defined-only',*(['-D'] if lib.startswith('libcudart') else []),path],text=True).splitlines()
    for key,func in funcs.items():
        rows=[s.split()[0] for s in syms if len(s.split())>2 and s.split()[1] in ('T','t') and s.split()[2].split('(')[0].split('@')[0]==func and 'cold' not in s and 'lambda' not in s and '::' not in s.split(')')[-1]]
        if len(rows)!=1: raise RuntimeError((key,rows))
        addr=int(rows[0],16)
        flags={'copy':' size=%dx:u64 kind=%cx:u32','fwd':' n=+8(%sp):s32'}.get(key,'')
        events.append((key,path,addr,flags))
tr=Path('/sys/kernel/tracing')
name='omnilive'+str(os.getpid())
inst=tr/'instances'/name
registered=[]
def event(msg):
    fd=os.open(tr/'uprobe_events',os.O_WRONLY|os.O_APPEND)
    try: os.write(fd,(msg+'\n').encode())
    finally: os.close(fd)
def cfg(file,val): (inst/file).write_text(str(val)+'\n')
def stop(*args):raise SystemExit(1)
signal.signal(signal.SIGTERM,stop)
inst.mkdir()
try:
    cfg('tracing_on',0)
    cfg('trace_clock','mono')
    cfg('buffer_size_kb',8192)
    # Only the single foreground llama-omni-server process in this WSL instance.
    assert subprocess.check_output(['pgrep','-x','llama-omni-serv'],text=True).split()==[str(pid)]
    for key,path,off,flags in events:
        for kind in ['p','r']:
            label=name+'/'+key+kind
            try:
                event(f'{kind}:{label} {path}:{hex(off)}'+(flags if kind=='p' else ''))
                registered.append(label)
                cfg('events/'+label+'/filter','comm == "llama-omni-serv"')
                cfg('events/'+label+'/enable',1)
            except OSError as exc:
                print('probe unavailable',key,kind,exc,file=sys.stderr)
                if key not in ('fwd','logits'):raise
    cfg('tracing_on',1)
    print('Ready',name, time.monotonic(),file=sys.stderr,flush=True)
    for i in range(700):
        if Path(sys.argv[2]).is_file() or not proc.exists():break
        time.sleep(0.1)
    cfg('tracing_on',0)
    print("Done",time.monotonic(),(inst/"trace").read_text().splitlines()[:4],file=sys.stderr)
    for line in (inst/'trace').read_text().splitlines():
        if line.startswith('#') or not line.strip():continue
        # Keep only thread, timestamp, tag, and numeric sizes. Omit ASLR addresses.
        import re
        m=re.search(r'-(\d+)\s+.*?(\d+\.\d+): (\w+): ',line)
        if not m:raise ValueError(line[:64])
        print(*m.groups(),*re.findall(r'(?:size|kind|n)=-?\d+',line))
    for stat in (inst/'per_cpu').glob('cpu*/stats'):
        for row in stat.read_text().splitlines():
            if row.startswith(('overrun:', 'dropped events:')) and int(row.split(':')[-1]):raise RuntimeError(row)
finally:
    cfg('tracing_on',0)
    inst.rmdir()
    for label in reversed(registered):event('-:'+label)
