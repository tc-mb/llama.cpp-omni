"""Slice routed MoE experts, preserving original GGUF blocks. No dequantization."""
from pathlib import Path
import struct,os,sys,re,hashlib,json,time,math
import numpy as np
import gguf
from collections import Counter
root=Path("outputs/full/activity")
meta=Path("outputs/gguf-pruned")
meta.mkdir(parents=True,exist_ok=True)
folder=Path(__file__).resolve().parents[1]
folder.mkdir(exist_ok=True)
src=next(folder.parent.glob('Mini*/*Q4_K_M.gguf'))
dst=folder/(src.stem+'-pruned-lt05-7038.gguf')
tmp=dst.with_suffix('.gguf.partial')
tag='qwen35moe'
def slices():
    if (root/'media.npz').is_file():
        with np.load(root/'media.npz',allow_pickle=False) as x:h=x['hits']
    else:
        import csv
        with (folder/'expert-ids.csv').open(encoding='utf-8-sig',newline='') as fd:
            rows=list(csv.DictReader(fd))
        assert all((int(r['layer']),int(r['old_id']))==divmod(i,256) for i,r in enumerate(rows))
        h=np.array([int(r['media_choices']) for r in rows],dtype=np.int64).reshape(40,256)
    assert h.shape==(40,256) and (h.sum(axis=1)==115433*8).all()
    retain=h*200>=115433
    assert int(retain.sum())==7038
    return retain
def pack(name,typ,values):
    b=name.encode()
    pair=struct.pack('<Q',len(b))+b
    if typ=='array':return pair+struct.pack('<IIQ',9,4,len(values))+np.asarray(values,'<u4').tobytes()
    b=values.encode()
    return pair+struct.pack('<IQ',8,len(b))+b
def put64(buf,off,v):struct.pack_into('<Q',buf,off,int(v))
def pos(field,idx):
    return field.offset+sum(x.nbytes for x in field.parts[:idx])
def digest(x):return hashlib.sha256(x).hexdigest()
def main():
    mask=slices()
    table=[np.flatnonzero(row).tolist() for row in mask]
    counts=[len(row) for row in table]
    assert min(counts)>8
    a=gguf.GGUFReader(src.as_posix())
    af=a.fields
    assert af['general.architecture'].contents()==tag
    assert af[tag+'.expert_count'].contents()==256 and af[tag+'.expert_used_count'].contents()==8
    assert af[tag+'.block_count'].contents()==40 and a.data_offset%32==0
    assert af['general.alignment'].contents()==32 and len(a.tensors)==733
    pattern=re.compile(r'blk\.(\d+)\.ffn_(?:gate_inp|(?:down|gate|up)_exps)\.weight')
    begin=a.tensors[0].field.offset
    extra=pack('pruning.experts_per_layer','array',counts)+pack('pruning.source_expert_ids','array',sum(table,[]))+pack('pruning.routing','text','MiniWoB++ 128 AV; remove hits * 200 < 115433; per-layer qwen35moe; top-8')
    last=a.tensors[-1].field
    end=pos(last,len(last.parts))
    assert a.data_offset-32<end<=a.data_offset
    prefix=bytearray(a.data[:begin])+extra+bytearray(a.data[begin:end])
    put64(prefix,16,struct.unpack_from('<Q',prefix,16)[0]+3)
    struct.pack_into('<I',prefix,pos(af[tag+'.expert_count'],-1),max(counts))
    align=(-len(prefix))%32
    prefix.extend(bytes(align))
    total=len(prefix)
    plan=[]
    affected=Counter()
    for t in a.tensors:
        m=pattern.fullmatch(t.name)
        nbytes=t.n_bytes
        start=total
        put64(prefix,pos(t.field,-1)+len(extra),start-len(prefix))
        keep=None
        if m:
            layer=int(m.group(1))
            assert t.shape[-1]==256 and not nbytes%256
            if 'gate_inp.' in t.name:
                assert t.tensor_type.name=='F32' and len(t.shape)==2
            else:assert len(t.shape)==3
            keep=table[layer]
            affected[layer]+=1
            put64(prefix,pos(t.field,3)+len(extra)+8*(len(t.shape)-1),len(keep))
            nbytes=t.n_bytes//256*len(keep)
        else:
            assert t.name.endswith(('attn_k_norm.weight','attn_q_norm.weight')) or 256 not in t.shape
        plan.append((t,start,keep,nbytes))
        total+=nbytes+(-nbytes)%32
    assert len(affected)==40 and set(affected.values())=={4}
    assert sum(1 for t in a.tensors if '_exps.' in t.name)==120
    print('plan',src.name,src.stat().st_size,'->',total,'removed',int((~mask).sum()),'experts in 160 tensors',flush=True)
    with (meta/'mapping.json').open('w',encoding='utf8') as f:
        json.dump(dict(model=dst.name,source=src.name,original_bytes=src.stat().st_size,new_bytes=total,positions=115433,kept=7038,removed=3202,keep_count=counts,new_id_to_old_id=table,removed_old_ids=[np.flatnonzero(~r).tolist() for r in mask]),f)
    if '--plan' in sys.argv:return
    checksum=hashlib.sha256()
    if '--verify' not in sys.argv:
        assert not dst.exists()
        if tmp.exists():raise FileExistsError(tmp)
        with tmp.open('xb',buffering=4*1024*1024) as f:
            def send(x):
                f.write(x)
                checksum.update(x)
            send(prefix)
            for t,start,keep,length in plan:
                assert start==f.tell()
                if keep is None:
                    for i in range(0,t.n_bytes,32*1024*1024):
                        send(a.data[t.data_offset+i:t.data_offset+min(i+32*1024*1024,t.n_bytes)])
                else:
                    stride=t.n_bytes//256
                    for j in keep:send(a.data[t.data_offset+j*stride:t.data_offset+(j+1)*stride])
                assert f.tell()==start+length
                send(bytes((-length)%32))
            assert f.tell()==total
            f.flush();os.fsync(f.fileno())
        print('bytes written',total,checksum.hexdigest(),flush=True)
    path=dst if dst.exists() else tmp
    z=gguf.GGUFReader(path.as_posix())
    assert len(z.tensors)==733 and len(z.fields)==len(a.fields)+3
    assert list(z.fields['pruning.experts_per_layer'].contents())==counts
    assert list(z.fields['pruning.source_expert_ids'].contents())==sum(table,[])
    assert z.fields[tag+'.expert_count'].contents()==max(counts) and z.fields[tag+'.expert_used_count'].contents()==8
    for k in af:
        if k not in (tag+'.expert_count','GGUF.kv_count'):
            assert b''.join(b.tobytes() for b in af[k].parts)==b''.join(b.tobytes() for b in z.fields[k].parts),k
    check=hashlib.sha256()
    check.update(z.data[:z.data_offset])
    for (t,start,keep,length),target in zip(plan,z.tensors,strict=True):
        assert target.name==t.name and target.tensor_type==t.tensor_type and target.n_bytes==length and target.data_offset==start,(t.name,target.name,t.tensor_type,target.tensor_type,target.n_bytes,length,target.data_offset,start)
        shape=list(t.shape)
        stride=t.n_bytes//256 if keep is not None else t.n_bytes
        if keep is not None:shape[-1]=len(keep)
        assert np.array_equal(target.shape,shape)
        if keep is None:keep=[0]
        for i,j in enumerate(keep):
            raw=a.data[t.data_offset+j*stride:t.data_offset+(j+1)*stride]
            actual=z.data[start+i*stride:start+(i+1)*stride]
            assert np.array_equal(raw,actual),(t.name,i,j)
            check.update(actual)
        check.update(z.data[start+length:start+length+(-length)%32])
    assert path.stat().st_size==total
    if '--verify' not in sys.argv:assert check.digest()==checksum.digest()
    del z,target,actual
    if path==tmp:tmp.rename(dst)
    report=dict(name=dst.name,bytes=total,removed_bytes=src.stat().st_size-total,sha256=check.hexdigest(),changed=160,exact_copies=573,experts=7038,top_k=8,minimum=min(counts),maximum=max(counts))
    (meta/'verified.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('VERIFIED',report,flush=True)
if __name__=='__main__':main()
