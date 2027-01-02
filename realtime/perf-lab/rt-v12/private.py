"""Isolated launches, with v10's verified local copy, locks and ASR/TTS configuration."""
import sys,re,os,signal,subprocess,time,json,urllib.request
from pathlib import Path
here=Path(__file__).resolve().parent
root=Path.home()/'minicpm55'
out=root/'perf-rt-v12'
out.mkdir(exist_ok=True)
os.chdir(root)
action,tag=sys.argv[1:3]
assert re.fullmatch('[a-z0-9]+',tag)
pidfile=out/(tag+'.pid')
def edit(s,k,v):
    assert s.count(k)==1,k
    return s.replace(k,v)
def check():
    pid=int(pidfile.read_text())
    p=Path('/proc')/str(pid)
    assert pid>1 and (p/'exe').resolve()==(root/'perf-pipeline/llama-omni-server').resolve()
    assert ('RT12_TAG='+tag).encode() in (p/'environ').read_bytes().split(b'\0')
    args=(p/'cmdline').read_bytes().decode().split('\0')
    assert args[args.index('--port')+1]=='19096' and args[args.index('--host')+1]=='127.0.0.1'
    return pid,p
if action=='start':
    mode=sys.argv[3]
    assert mode in ('base','gdn','std','fast','wide','release','auto','low')
    src=(here.parent/'still-v10/trial.sh').read_text()
    src=edit(src,'echo $$ >perf-still-v10/server.pid',f'''export RT12_TAG={tag} OMNI_STILL_VIDEO=guard
unset OMNI_STILL_TEST_FILE OMNI_STILL_TRIAL OMNI_RT8_TRIAL OMNI_RT8_TEST_PATH H7_SWEEP H7_PROFILE OMNI_BENCH_CSV
export H6_LIMIT=8 H6_MIN=2 H7_PACK=0
echo $$ >"{pidfile}"''')
    src=edit(src,'--port 19095','--port 19096')
    additions=''
    if mode!='base':
        additions+='export LD_LIBRARY_PATH="$PWD/perf-sm-v11/gdn:$LD_LIBRARY_PATH" OMNI_GDN_VIEW=1 OMNI_GDN_VIEW_TRACE=1\n'
    if mode not in ('base','gdn'):
        additions+='export LD_LIBRARY_PATH="$PWD/perf-rt-v12:$PWD/perf-decode-v8/cpu:$LD_LIBRARY_PATH" H8_CPU=1 OMNI_RT8_FLAGS=3 H8_COUNT=1\n'
    if mode in ('fast','max'):additions+='cpu=28\n'
    if mode in ('wide','max'):additions+='export H6_PLAN="$PWD/perf-rt-v12/wide.tsv";test -s "$H6_PLAN"\n'
    src=edit(src,'cd partial\n',additions+'cd partial\n')
    if mode in ('release','auto','low'):
        src=(here/'start.sh').read_text()
        src=edit(src,'here=$(cd "$(dirname "$0")" && pwd)',f'here="{here}"')
        src=edit(src,'echo $$ >perf-rt-v12/server.pid',f'''export RT12_TAG={tag} OMNI_GDN_VIEW_TRACE=1 H8_COUNT=1 OMNI_STILL_TRACE=1
echo $$ >"{pidfile}"''')
        src=edit(src,'--port 19095','--port 19096')
        if mode!='release':
            src=edit(src,'dir=$PWD/cua-run/weights','dir=/dev/shm/minicpm-fa6')
            src=edit(src,'test "$dir/$model" -ef "$full/$model"', '''test -s perf-fa6/verified && test -O "$dir/$model" && test "$(stat -c %s "$dir/$model")" = "$(stat -c %s "$full/$model")"''')
        if mode=='low':
            # Test-only: increase the reservation by 1GiB to emulate headroom loss.
            src=edit(src,'RT12_RESERVE=3072','RT12_RESERVE=4096')
    file=out/(tag+'.sh')
    file.write_text(src)
    os.execv('/bin/bash',['bash',str(file)])
elif action=='stop':
    pid,p=check()
    with urllib.request.urlopen("http://127.0.0.1:19096/live",timeout=5) as f:d=json.load(f)
    assert d['sessions']==d['stalled']==0 and d['status']=='ok'
    assert not subprocess.check_output(['ss','-Hnt','state','established','( sport = :19096 )']).strip()
    assert check()[0]==pid
    os.kill(pid,signal.SIGINT)
    for j in range(180):
        if not p.exists():break
        time.sleep(.1)
    assert not p.exists()
elif action=='maps':
    pid,p=check()
    paths=set(t.split()[-1] for t in (p/'maps').read_text().splitlines() if re.search(r'lib(omni|llama|ggml-cpu|hot_v6|ggml-cuda)\.so',t))
    print((p/'cmdline').read_text().replace('\0',' '))
    print(*sorted(paths),sep='\n')
else: raise ValueError(action)
