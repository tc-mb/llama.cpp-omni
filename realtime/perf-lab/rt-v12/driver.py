"""Windows only. No production port/process changes. Each run owns a local gateway and backend."""
import subprocess as sp,sys,os,time,psutil,urllib.request,json,re
from pathlib import Path
here=Path(__file__).resolve().parent
os.chdir(here)
tag,mode=sys.argv[1:3]
assert re.fullmatch('[a-z0-9]+',tag)
base=here/'results'/tag
cases=sys.argv[3:] or ['short','desk','green','text','short']
def ports():
    return [c for c in psutil.net_connections('tcp') if c.laddr and c.status in ('LISTEN','ESTABLISHED')]
def gpu(start=False):
    for i in range(8):
        free,load=map(int,sp.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(','))
        assert free>(11600 if start else 520),(free,load)
        if load<60:break
        time.sleep(.55)
    assert load<60,(free,load)
    print('free',free,'util',load,flush=True)
def wsl(verb):
    return ['wsl.exe','-d','Ubuntu','--exec','python3','-B','/mnt/d/llama-omni-models/perf-lab/rt-v12/private.py',verb,tag,mode]
def live():
    try:
        with urllib.request.urlopen('http://127.0.0.1:19096/live',timeout=3) as f:s=json.load(f)
        return s['status']=='ok' and s['sessions']==s['stalled']==0
    except OSError:return False
def wait_for(cond,secs=20):
    until=time.time()+secs
    while not cond():
        if time.time()>until:raise RuntimeError('timed out')
        time.sleep(.25)
assert not [c for c in ports() if c.laddr.port in (19095,19096,8067) or (c.laddr.port==8066 and c.status=='ESTABLISHED')]
gpu(True)
base.mkdir(exist_ok=False)
(base/'mode').write_text(mode)
gw=server=mon=None
try:
    gw=sp.Popen(['node','gateway.cjs'],stdin=sp.PIPE,stdout=(base/'gateway.log').open('wb'),stderr=sp.STDOUT)
    wait_for(lambda:gw.poll()!=None or any(c.laddr.port==8067 and c.pid==gw.pid for c in ports()))
    assert gw.poll() is None,(base/'gateway.log').read_text()[-400:]
    mon=sp.Popen(['nvidia-smi','--query-gpu=timestamp,pstate,clocks.sm,clocks.mem,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw','--format=csv,noheader,nounits','-lms','250'],stdout=(base/'gpu.csv').open('wb'))
    server=sp.Popen(wsl('start'),stdout=(base/'backend.log').open('wb'),stderr=sp.STDOUT)
    wait_for(lambda:server.poll()!=None or live())
    assert server.poll() is None,(base/'backend.log').read_text(errors='replace')[-500:]
    sp.run(wsl('maps'),check=True,stdout=(base/'maps').open('wb'))
    for j,case in enumerate(cases):
        wait_for(live)
        gpu()
        print(tag,j,case,time.strftime('%H:%M:%S'),flush=True)
        path=base/f'{j:02}-{case}.json'
        sp.run([sys.executable,'-B','client/replay.py',case,'--run','--output',str(path)],check=True,timeout=420)
        time.sleep(.7)
finally:
    if gw and gw.poll() is None:
        gw.stdin.close()
        gw.wait(timeout=10)
    if mon and mon.poll() is None:
        mon.terminate();mon.wait(10)
    if server and server.poll() is None:
        wait_for(live,60)
        time.sleep(1)
        sp.run(wsl('stop'),check=True,timeout=26)
        server.wait(timeout=12)
    print('finished',tag,flush=True)
