"""Build an isolated attention variant from v5 objects, preserving the deployed build."""
import shlex,subprocess,json,os,sys
from pathlib import Path
base=Path.home()/'minicpm55'
src=base/'partial/ggml/src/ggml-cuda'
here=Path(__file__).resolve().parent
target=sys.argv[1] if len(sys.argv)>1 else 'lab'
assert target in ['lab','fixed','trace']
out=base/'perf-fa6'/target
out.mkdir(parents=True,exist_ok=True)
commands=json.load(open(base/'build/compile_commands.json'))
def compile_unit(path,code):
    entry=next(e for e in commands if e['file']==str(path))
    work=Path(entry['directory'])
    args=shlex.split(entry['command'])
    new=out/path.name
    new.write_text(code)
    idx=args.index('-o')+1
    obj=args[idx]
    args[idx]=str(out/(path.name+'.o'))
    args[args.index(str(path))]=str(new)
    args+=['-I'+str(src),'-I'+str(path.parent)]
    if target=='trace':args+=['-lineinfo']
    subprocess.run(args,check=True,cwd=work)
    return work,obj,args[idx]
code=(src/'fattn.cu').read_text()
key='void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {'
assert code.count(key)==1
if target!='fixed':
    code=code.replace(key,key+'\n'+(here/'lab.inc').read_text())
if (here/'select.inc').exists() and target!='trace':
    code=code.replace(key,key+'\n'+(here/'select.inc').read_text())
work,obj,repl=compile_unit(src/'fattn.cu',code)
cmake=work/'CMakeFiles/ggml-cuda.dir'
objects=shlex.split((cmake/'objects1.rsp').read_text())
objects[objects.index(obj)]=repl
if target=='trace' or (here/'kernel.py').exists():
    path=src/'template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_8.cu'
    original=(src/'fattn-mma-f16.cuh').read_text()
    if target!='trace':
        from kernel import patch
        original=patch(original)
    (out/'local.cuh').write_text(original)
    work,old,new=compile_unit(path,path.read_text().replace('../fattn-mma-f16.cuh','local.cuh'))
    objects[objects.index(old)]=new
for name,loc in [('mmq','perf-kernels'),('topk-moe','perf-topk'),('ggml-cuda','perf-gdn5')]:
    objects[objects.index('CMakeFiles/ggml-cuda.dir/'+name+'.cu.o')]=str(base/loc/(name+'.cu.o'))
objects.extend([str(base/'perf-cutlass/cpm.cu.o'),str(base/'perf-gdn5/gdn5.cu.o')])
link=shlex.split((cmake/'link.txt').read_text())
i=link.index('@CMakeFiles/ggml-cuda.dir/objects1.rsp')
link[i:i+1]=objects
tmp=out/'libggml-cuda.so.0.new'
link[link.index('-o')+1]=str(tmp)
subprocess.run(link,cwd=work,check=True)
os.replace(tmp,out/'libggml-cuda.so.0')
print(out)
