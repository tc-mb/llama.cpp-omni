"""Run an isolated single-GPU trial. Never replace an existing listener."""
import os, subprocess as sp, time, sys, uuid
from pathlib import Path
import requests

here = Path(__file__).resolve().parent
os.chdir(here.parent)
wsl = ['wsl','-d','Ubuntu','--exec']
start = '/mnt/d/llama-omni-models/pruned-lt05/run_pruned.sh'
def live():
    try:
        r = requests.get('http://127.0.0.1:19095/live',timeout=3)
    except requests.ConnectionError:
        return None
    r.raise_for_status()
    return r.json()

def test(name, *flags, cases=None, trace=False):
    assert name.replace('-','').isalnum()
    trial = 'OMNI_LAB_TRIAL=' + uuid.uuid4().hex
    if (here/'results'/f'{name}.log').exists() or (here/'results'/name).exists():
        name += '-' + trial[-8:]
    if live() is not None:
        raise RuntimeError('19095 already in use')
    sp.run(['nvidia-smi','--query-gpu=memory.free,utilization.gpu,clocks.sm','--format=csv'],check=True)
    mem = int(sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
    if mem < 12000:
        raise RuntimeError('Not enough free VRAM for trial')
    print('Starting', name, flags, flush=True)
    ns = '/mnt/d/llama-omni-models/perf-lab/nsight/trace.sh'
    monitor = wsl+['env','OMNI_NSYS_SESSION='+name,'bash',ns]
    launch = ['OMNI_NSYS_SESSION='+name,'OMNI_NSYS_GRAPH=node','bash',ns,'launch'] if trace else []
    with (here/'results'/f'{name}.log').open('x') as f:
        p = sp.Popen(wsl+['env',trial,'PRUNED_PORT=19095','PRUNED_NGL=26','PRUNED_POOL=1',
            'GGML_CPU_MINICPM_VNNI=1','PRUNED_MMQ=16','GGML_CUDA_MINICPM_LOG=1',
            'OMNI_FC_TRACE=1', *flags,*launch,'bash',start], stdout=f,stderr=sp.STDOUT)
        for _ in range(30):
            if p.poll() is not None:
                raise RuntimeError('Failed to start')
            if live() is not None:
                break
            time.sleep(.25)
        else:
            raise RuntimeError('Cannot reach backend')
        pid = sp.check_output(wsl+['bash','-c','cat ~/minicpm55/pruned-lt05/server.pid'],text=True).strip()
        assert pid.isdigit()
        try:
            if cases is None:
                cases = [('', ['-n','3']), ('desk',['-n','1','--silent','10','--listen-only',
                    '--policy',here/'fc/desktop-policy.json','--latency','--omit-tts'])]
            if trace:
                sp.run([sys.executable,'-u',here/'bench.py',name+'warm','-n','1'],check=True)
                sp.run(monitor+['begin',name],check=True)
            try:
                for suffix, args in cases:
                    sp.run([sys.executable,'-u',here/'bench.py',name+suffix,*args],check=True)
            finally:
                if trace:
                    sp.run(monitor+['end'],check=True)
        finally:
            if p.poll() is None:
                state = live()
                if not state or state['sessions'] or state['stalled'] or state['status'] != 'ok':
                    raise RuntimeError('Backend in use, not stopping')
                sp.run(wsl+['bash','-c',r'''set -eu
                    p=$1
                    test "$(cat ~/minicpm55/pruned-lt05/server.pid)" = "$p"
                    test "$(basename "$(readlink /proc/$p/exe)")" = llama-omni-server
                    tr '\0' '\n' < /proc/$p/environ | grep -Fxq "$2"
                    modeldir="$HOME/minicpm55/pruned-lt05/weights/"
                    if tr '\0' '\n' < /proc/$p/environ | grep -Fx 'PRUNED_TMPFS=1'; then
                        modeldir=/dev/shm/cpm55-v2/pruned-lt05/weights/
                    fi
                    tr '\0' ' ' < /proc/$p/cmdline | grep -F "$modeldir" | grep -F -- '--port 19095'
                    curl -sf --max-time 2 http://127.0.0.1:19095/live | python3 -c 'import json,sys;s=json.load(sys.stdin); assert s["sessions"]==s["stalled"]==0 and s["status"]=="ok"'
                    conns=$(ss -Hnt state established '( sport = :19095 )')
                    test -z "$conns"
                    kill -INT "$p"''','bash',pid,trial],check=True)
                p.wait(timeout=12)
                time.sleep(1)

if __name__ == '__main__':
    presets = {
        'local26':['PRUNED_LOCAL_OPS=1','PRUNED_FC=1'],
        'moe26':['PRUNED_HOST_MOE=1','PRUNED_FC=1'],
        'hybrid26':['PRUNED_FC=1'],
        'plain26':['PRUNED_LOCAL_OPS=1'],
        'local24':['PRUNED_NGL=24','PRUNED_LOCAL_OPS=1','PRUNED_FC=1'],
        'trunk19':['PRUNED_NGL=41','PRUNED_CPU_MOE=19','PRUNED_LOCAL_OPS=1','PRUNED_FC=1'],
        'trunk18':['PRUNED_NGL=41','PRUNED_CPU_MOE=18','PRUNED_LOCAL_OPS=1','PRUNED_FC=1'],
        'trunkplain':['PRUNED_NGL=41','PRUNED_CPU_MOE=19','PRUNED_LOCAL_OPS=1'],
        'moeplain':['PRUNED_HOST_MOE=1'],
    }
    for key in sys.argv[1:]:
        test(key, *presets[key])
