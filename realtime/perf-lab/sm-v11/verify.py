import os
from pathlib import Path
import csv,hashlib,statistics as st,re
x=Path.home()/'minicpm55/perf-sm-v11'
r=Path(os.getenv('SM11_OUT',Path(__file__).resolve().parent/'results'))
def read(stem,frames):
    f=x/(stem+'.bin')
    assert f.stat().st_size==frames*11*248168*4
    dig=hashlib.sha256()
    with f.open('rb') as h:
        for block in iter(lambda:h.read(1024*1024),b''):dig.update(block)
    log=(x/(stem+'.log')).read_text()
    times=list(csv.reader((x/(stem+'.csv')).open()))
    assert len(times)==frames*11
    assert 'n_seq_max     = 1' in log
    loads=(x/(stem+'.libs')).read_text()
    if stem.endswith('both'):
        assert 'perf-sm-v11/gdn/libllama.so.0' in loads and 'perf-sm-v11/libhot_v6.so' in loads
    else:
        assert 'build/bin/libllama.so.0' in loads and 'perf-hot-v7/libhot_v6.so' in loads
    assert 'perf-gdn5/libggml-cuda.so.0' in loads and 'packed6/libggml-cpu.so.0' in loads
    return log,times,dig.hexdigest()
logs=[]
base=read('probe-base',4)
both=read('probe-both',4)
assert base[2]==both[2]
assert 'eligible=1 view=1' in both[0] and 'rs_z=0' in both[0] and '[pair11]' in both[0]
logs.append(f'44 steps x 248168 logits: PASS sha256={base[2]}')
logs.append('pair launches='+str(both[0].count('[pair11]')))
logs.extend(line for line in both[0].splitlines() if line.startswith('[gdn11]') or line.startswith('[hot6] frame='))
metrics=['hot_kernel_ms','upload_ms','download_ms','gpu_wait_ms','prefill_ms','decode_ms','unit_ms']
byrun=[]
records=[]
hashes=[]
for i,variant in enumerate(('base','both','both','base'),1):
    log,times,sha=read(f'timed-{i}-{variant}',16)
    hashes.append(sha)
    ls6=re.findall(r'\[hot6\] frame=(.*)',log)
    ls7=re.findall(r'\[hot7\] frame=(.*)',log)
    assert len(ls6)==16 and len(ls7)==16
    obs=[]
    for j,(l6,l7) in enumerate(zip(ls6,ls7)):
        assert int(l6.split()[0])==int(l7.split()[0])==j+1
        def val(line,k):return float(re.search(r'\b'+k+r'=([0-9.]+)',line).group(1))
        latency=[float(row[4]) for row in times[j*11:j*11+11]]
        assert [int(row[3]) for row in times[j*11:j*11+11]]==[84]+[1]*10
        point=[val(l7,'kernel_ms'),val(l7,'input_ms'),val(l7,'return_ms'),val(l6,'wait_us')/1000,latency[0],st.mean(latency[1:]),sum(latency)]
        assert point[0]>0 and point[4]>point[0]
        records.append([i,variant,j+1,int(j<4),int(val(l6,'pf'))]+[round(z,5) for z in point])
        if j>=4:obs.append(point)
    byrun.append(obs)
assert len(set(hashes))==1
assert all(len(set(row[4] for row in records[j::16]))==1 for j in range(16))
logs.append(f'176 steps x 248168 logits, all ABBA runs: PASS sha256={hashes[0]}')
(r/'logits.txt').write_text('\n'.join(logs)+'\n')
with (r/'frames.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['run','variant','frame','warmup','hot_routes']+metrics)
    w.writerows(records)
with (r/'model.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['mean_ms','base1','both2','both3','base4','base','both','diff_ms','saved_pct','faster_pairs','total_pairs'])
    for c,name in enumerate(metrics):
        avg=[st.mean(v[c] for v in rr) for rr in byrun]
        a=(avg[0]+avg[3])/2;b=(avg[1]+avg[2])/2
        pairs=list(zip(byrun[0]+byrun[3],byrun[1]+byrun[2]))
        w.writerow([name]+[round(t,4) for t in avg+[a,b,a-b,100*(1-b/a)]]+[sum(x[c]>y[c] for x,y in pairs),len(pairs)])
print((r/'model.csv').read_text())
