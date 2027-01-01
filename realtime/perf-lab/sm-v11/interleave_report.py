import csv,statistics as st,random,re,os
from pathlib import Path
p=Path.home()/'minicpm55/perf-sm-v11/interleave'
r=Path(os.getenv('SM11_OUT',Path(__file__).resolve().parent/'results'))
def val(line,k):return float(re.search(r'\b'+k+r'=([0-9.]+)',line).group(1))
labels=['off','pair','view','both']
keys=['kernel','wait','prefill','decode','unit']
def read_test(p):
    log=(p/'compare.log').read_text()
    rows=list(csv.reader((p/'compare.csv').open()))
    six=re.findall(r'\[hot6\] frame=(.*)',log)
    seven=re.findall(r'\[hot7\] frame=(.*)',log)
    assert len(six)==len(seven)==68 and len(rows)==748
    assert (p/'compare.bin').stat().st_size==187*248168*4
    assert log.count('eligible=1 view=1')==log.count('eligible=1 view=0')==34
    assert not any('published=0' not in line for line in six)
    points=[]
    groups=[{} for i in range(17)]
    for t,(s,u) in enumerate(zip(six,seven)):
        assert int(s.split()[0])==int(u.split()[0])==t+1
        block=rows[t*11:t*11+11]
        mode=int(block[0][1])
        assert all(int(b[0])==t and int(b[1])==mode for b in block)
        assert [int(b[3]) for b in block]==[84]+[1]*10
        lat=[float(b[4]) for b in block]
        result=[val(u,'kernel_ms'),val(s,'wait_us')/1000,lat[0],st.mean(lat[1:]),sum(lat)]
        g=t//4
        points.append([g,t%4,labels[mode],int(val(s,'pf')),*[round(f,5) for f in result]])
        groups[g][mode]=result
    for g in range(17):
        assert len(groups[g])==4 and len({v[3] for v in points[4*g:4*g+4]})==1
    return points,groups[1:]
points,groups=read_test(p)
points2,groups2=read_test(p.parent/'reverse')
points=[['first',*v] for v in points]+[['reverse',*v] for v in points2]
groups+=groups2
n=len(groups)
with (r/'interleaved.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['pass','group','position','mode','hot_routes']+[k+'_ms' for k in keys])
    w.writerows(points)
rng=random.Random(111)
choices=[rng.choices(range(n),k=n) for i in range(10000)]
with (r/'effects.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['metric_ms',*labels,'effect','saved_mean_ms','saved_median_ms','wins','n','mean_first','mean_reverse','boot025','boot975'])
    for i,key in enumerate(keys):
        columns=[[g[m][i] for g in groups] for m in range(4)]
        means=[round(st.mean(v),4) for v in columns]
        for label,fn in [('pair',lambda a,b,c,d:(a+c-b-d)/2),('view',lambda a,b,c,d:(a+b-c-d)/2),('both_vs_off',lambda a,b,c,d:a-d)]:
            vals=[fn(*x) for x in zip(*columns)]
            boot=sorted(sum(vals[k] for k in sample)/n for sample in choices)
            w.writerow([key,*means,label,round(st.mean(vals),4),round(st.median(vals),4),sum(x>0 for x in vals),len(vals),round(st.mean(vals[:16]),4),round(st.mean(vals[16:]),4),round(boot[249],4),round(boot[9749],4)])
print((r/'effects.csv').read_text())
