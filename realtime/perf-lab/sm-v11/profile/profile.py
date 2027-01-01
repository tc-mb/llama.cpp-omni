"""Offline kernel attribution on handV9a. Runtime launch correlation, not range overlap."""
import sqlite3,csv,statistics as st
from bisect import bisect_right
from collections import defaultdict,Counter
from pathlib import Path
MS=1e6
C='CUPTI_ACTIVITY_KIND_'
def read(db):
    query=db.execute
    names=dict(query("SELECT id,value FROM StringIds"))
    marks=list(query("SELECT start,end,globalTid,text FROM NVTX_EVENTS WHERE end>start AND text LIKE 'decode/%' ORDER BY start"))
    seq=[]; anchor={}; starts=defaultdict(list)
    threads=sorted({tid for a,b,tid,t in marks if t in ('decode/embd/81','decode/embd/84','decode/embd/100')},key=lambda tid:min(a for a,b,x,t in marks if x==tid))
    assert len(threads)==2
    for a,b,tid,t in marks:
        _,op,n=t.split('/');n=int(n)
        if op=='embd' and n==60: anchor.pop(tid,None)
        if op=='embd' and n in (81,84,100):anchor[tid]=anchor.get(tid,-1)+1
        if tid not in anchor:continue
        assert op=='embd' and n in (81,84,100) or op=='tokens' and n in (1,3,4,6,8),t
        idx=len(seq)
        starts[tid].append((a,idx))
        seq.append(dict(idx=idx,case=['short','text'][threads.index(tid)],unit=anchor[tid],n=n,start=a,end=b,tid=tid))
    links={}; kernels=defaultdict(list); apis=defaultdict(list)
    def locate(tid,a):
        if tid not in starts:return
        l=starts[tid]
        k=bisect_right(l,(a,len(seq)))-1
        if k<0:return
        i=l[k][1]
        if a<seq[i]['end']:return i
    for a,b,tid,n,c in query('SELECT start,end,globalTid,nameId,correlationId FROM '+C+'RUNTIME WHERE end>=start'):
        i=locate(tid,a)
        if i is None:continue
        if c:
            assert (tid>>24,c) not in links
            links[(tid>>24,c)]=i
        apis[i].append((a,b,names[n].split('_v')[0]))
    for a,b,p,c,s,d,x,y,z,X,Y,Z,reg,stream in query('SELECT start,end,globalPid,correlationId,shortName,demangledName,gridX,gridY,gridZ,blockX,blockY,blockZ,registersPerThread,streamId FROM '+C+'KERNEL WHERE deviceId=0 AND end>start'):
        i=links.get((p>>24,c))
        if i is not None:kernels[i].append((a,b,names[s],names[d],x,y,z,X,Y,Z,reg,stream))
    return seq,kernels,apis

def bucket(k):
    _,_,s,t,x,y,z,*_=k
    if s=='mul_mat_vec_q':
        q={'12':'q4k','14':'q6k'}[t.split('ggml_type)')[1].split(',')[0]]
        if x in (124084,248168,128,64):
            assert q=='q6k' and y==z==1
            return 'vocab_full' if x>128 else 'vocab_control'
        return 'mmvq_'+q
    if s in ('first_layer','final_layer','quant'):return 'hot_'+s
    if s=='k_get_rows_float' and y==2048 and x==z==1:return 'get_rows_large'
    if s=='k_get_rows_float':return 'get_rows_other'
    if s=='cpm_top8':return 'top8_up_gate' if y==8 and x==128 else 'top8_down'
    return s

def merge(ranges):
    out=[]
    for a,b in sorted(ranges):
        if out and a<=out[-1][1]:out[-1]=(out[-1][0],max(b,out[-1][1]))
        else:out.append((a,b))
    return out

def duration(ranges):return sum(b-a for a,b in merge(ranges))/MS

def overlap(x,y):
    x=merge(x);y=merge(y);i=j=acc=0
    while i<len(x) and j<len(y):
        acc+=max(0,min(x[i][1],y[j][1])-max(x[i][0],y[j][0]))
        if x[i][1]<y[j][1]:i+=1
        else:j+=1
    return acc/MS

def save(out,name,rows):
    rows=list(rows)
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        for row in rows:
            w.writerow({k:round(v,7) if isinstance(v,float) else v for k,v in row.items()})

def sass(db,out,base):
    import re,subprocess,hashlib
    def sha(path):
        with path.open('rb') as f:
            h=hashlib.sha256()
            while blob:=f.read(1<<20):h.update(blob)
            return h.hexdigest()
    lib=base/'perf-gdn5/libggml-cuda.so.0'
    hot=base/'perf-hot-v7/libhot_v6.so'
    candidates=defaultdict(dict)
    symbols=['mul_mat_vec_q','mul_mat_vec_q_moe','mul_mat_q','minicpm_mmq','cpm_top8','first_layer','final_layer','quant']
    for n,m in db.execute('SELECT DISTINCT s.value,m.value FROM '+C+'KERNEL k JOIN StringIds s ON k.shortName=s.id JOIN StringIds m ON k.mangledName=m.id'):
        if n in symbols:
            candidates[hot if n in ['first_layer','final_layer','quant'] else lib][m]=n
    rows=[]
    for binary,names in candidates.items():
        key=sha(binary)
        args=['/usr/local/cuda-12.8/bin/cuobjdump','-sass','-arch','sm_89','-fun',','.join(sorted(names)),str(binary)]
        p=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,check=True)
        counters={}
        for line in p.stdout.splitlines():
            if 'Function :' in line:
                symbol=line.split('Function :')[1].strip()
                count=counters.setdefault(symbol,Counter())
            elif code:=re.search(r'\b(IDP\.4A|IMMA|HMMA|DP4A)\.',line):
                count[code[1]]+=1
        for m,n in sorted(names.items()):
            assert m in counters,(m,'function missing')
            count=counters[m]
            rows.append(dict(binary=binary.name,sha256=key,kernel=n,idp4a=count['IDP.4A']+count['DP4A'],imma=count['IMMA'],hmma=count['HMMA'],symbol=m))
    save(out,'sass',rows)
    for name in symbols:
        r=[z for z in rows if z['kernel']==name]
        print('SASS',name,len(r),[sum(z[k]>0 for z in r) for k in ('idp4a','imma','hmma')])

def main():
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    default=Path.home()/'minicpm55'
    ap.add_argument('db',type=Path,nargs='?',default=default/'perf-nsys/handV9a.sqlite')
    ap.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument('--sass',action='store_true',help='Offline SM89 disassembly of local GDN5 and hot-v7 binaries')
    ap.add_argument('--base',type=Path,default=default)
    args=ap.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(args.db.resolve(strict=True).as_uri()+'?mode=ro&immutable=1',uri=True)
    db.execute('PRAGMA query_only=ON')
    db.execute('PRAGMA temp_store=memory')
    seq,kernels,apis=read(db)
    if args.sass:sass(db,out,args.base)
    cpu=defaultdict(list)
    for a,b,tid,t in db.execute("SELECT start,end,globalTid,text FROM NVTX_EVENTS WHERE end>start AND text LIKE 'graph/CPU/%'"):
        cpu[tid].append((a,b))
    db.close()
    groups=defaultdict(list)
    calls=[]
    for d in seq:
        i=d['idx'];n=d['n'];ks=kernels[i]
        phase='single' if n==1 else 'group' if n<=8 else 'prefill'
        head,=[bucket(k) for k in ks if bucket(k).startswith('vocab_')]
        groups[phase].append(i)
        if n==1:
            groups['single_'+head].append(i)
            groups['single_'+d['case']].append(i)
        else:
            groups[phase+'_'+str(n)].append(i)
            if n<=8:groups['group_'+d['case']].append(i)
        if d['case']=='text' and d['unit']==0 and n==1:groups['text48'].append(i)
        if d['case']=='short' and n in (4,6,8):groups['tool_4_6_8'].append(i)
        a=d['start'];b=d['end'];tail=max([b]+[k[1] for k in ks])
        cr=[(s,e) for s,e in cpu[d['tid']] if a<=s<b]
        kr=[k[:2] for k in ks]
        row=dict(**d,phase=phase,head=head,host_ms=(b-a)/MS,host_thru_gpu_ms=(tail-a)/MS,
                 launches=len(ks),kernel_sum_ms=sum((k[1]-k[0]) for k in ks)/MS,
                 kernel_union_ms=duration(kr),cpu_ms=duration(cr),kernel_cpu_overlap_ms=overlap(kr,cr),
                 end_last_kernel=tail)
        if n>1:
            hk=[k[:2] for k in ks if bucket(k).startswith('hot_')]
            row.update(hot_union_ms=duration(hk),hot_cpu_overlap_ms=overlap(hk,cr))
        calls.append(row)
    assert len(groups['single'])==92 and len(groups['prefill'])==12 and len(groups['group'])==14
    assert len(groups['text48'])==48
    save(out,'calls',calls)
    summary=[];cost=[];byshape=[];limits=[]
    for group,ids in groups.items():
        prefix=dict(group=group,calls=len(ids))
        n=len(ids)
        def avg(col):return st.mean(calls[i].get(col,0) for i in ids)
        combined=duration([(calls[i]['start'],calls[i]['end_last_kernel']) for i in ids])
        gsum=sum(calls[i]['kernel_sum_ms'] for i in ids)
        summary.append(dict(**prefix,tokens=sum(calls[i]['n'] for i in ids),
            host_ms=avg('host_ms'),thru_gpu_ms=avg('host_thru_gpu_ms'),kernel_sum_ms=avg('kernel_sum_ms'),
            kernel_union_ms=avg('kernel_union_ms'),cpu_ms=avg('cpu_ms'),kernel_cpu_overlap_ms=avg('kernel_cpu_overlap_ms'),
            hot_ms=avg('hot_union_ms'),hot_cpu_overlap_ms=avg('hot_cpu_overlap_ms'),
            launches_per_call=avg('launches'),full_heads=sum(calls[i]['head']=='vocab_full' for i in ids),
            active_range_union_ms=combined,kernel_total_ms=gsum))
        times=defaultdict(list);shapes=defaultdict(list)
        for i in ids:
            for k in kernels[i]:
                a,b,s,t,x,y,z,X,Y,Z,reg,stream=k
                times[bucket(k)].append((b-a)/MS)
                if group in ('single','group','prefill'):
                    shapes[bucket(k),t.split('>(')[0].split('(')[0] if '<' not in t else t.split('>(')[0]+'>',x,y,z,X,Y,Z,reg].append((b-a)/MS)
        for key,vals in sorted(times.items(),key=lambda item:-sum(item[1])):
            cost.append(dict(**prefix,category=key,count=len(vals),ms_total=sum(vals),ms_per_call=sum(vals)/n,
                mean_us=1000*st.mean(vals),median_us=1000*st.median(vals),kernel_sum_pct=100*sum(vals)/gsum))
        for key,vals in sorted(shapes.items(),key=lambda item:-sum(item[1])):
            cat,sym,x,y,z,X,Y,Z,reg=key
            byshape.append(dict(**prefix,category=cat,count=len(vals),ms_total=sum(vals),ms_per_call=sum(vals)/n,
                mean_us=1000*st.mean(vals),median_us=1000*st.median(vals),grid_x=x,grid_y=y,grid_z=z,
                block_x=X,block_y=Y,block_z=Z,registers=reg,symbol=sym))
        base_mmvq=['mmvq_q4k','mmvq_q6k']
        for what,names in [('dense_mmvq',base_mmvq),('full_head',['vocab_full']),
            ('hot',['hot_first_layer','hot_final_layer','hot_quant']),('get_rows_large',['get_rows_large']),
            ('expert_dp4a',['top8_up_gate','top8_down','mul_mat_vec_q_moe']),
            ('all_dp4a_dots',base_mmvq+['vocab_control','vocab_full','hot_first_layer','hot_final_layer','top8_up_gate','top8_down','mul_mat_vec_q_moe'])]:
            a=sum(sum(times[nm]) for nm in names)
            limits.append(dict(**prefix,target=what,raw_ms_per_call=a/n,
                max_ms_if_20pct_faster=a/6/n,max_ms_if_2x=a/2/n,
                max_pct_if_2x=50*a/combined,removal_pct=100*a/combined))
    for name,rows in [('summary',summary),('cost',cost),('shapes',byshape),('ceilings',limits)]:
        save(out,name,rows)
    for r in summary:
        print(r['group'],r['calls'],*(round(r[k],3) for k in ('host_ms','thru_gpu_ms','kernel_sum_ms','kernel_union_ms','cpu_ms','kernel_cpu_overlap_ms','hot_ms','hot_cpu_overlap_ms')))

if __name__=='__main__':main()
