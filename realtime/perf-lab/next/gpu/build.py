"""Compile a private v4 overlay. Does not start, update or stop any service."""
from pathlib import Path
import json,shlex,subprocess,os,hashlib
root=Path.home()/'minicpm55'
out=root/'perf-gpu5'
out.mkdir(exist_ok=True)
here=Path(__file__).resolve().parent
lab=here.parent.parent
src=root/'partial/ggml/src/ggml-cuda'
base=root/'perf-cutlass'
entry=next(x for x in json.load(open(root/'build/compile_commands.json')) if x['file']==str(src/'ggml-cuda.cu'))
work=Path(entry['directory'])
cmake=work/'CMakeFiles/ggml-cuda.dir'
cc=shlex.split(entry['command'])
old_obj=cc[cc.index('-o')+1]
cc.extend('-I'+str(p) for p in (src,base/'cutlass/include',lab/'cutlass',base,lab/'stream',here))
graph=(root/'perf-stream/ggml-cuda.cu').read_text()
def one(s,t):
    global graph
    if graph.count(s)!=1:raise RuntimeError('mismatch '+s)
    graph=graph.replace(s,t)
key='#include "dense4.cuh"'
one(key,key+'\n#include "gpu5.cuh"')
key='            ggml_cuda_op_gated_delta_net(ctx, dst);'
one(key,'            if (gpu5::try_gdn(ctx,dst)) break;\n'+key)
key='static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {'
one(key,key+'\n    gpu5::begin();')
for expr in ['ggml_cuda_graph_get_variant_key(cuda_ctx, cgraph)','ggml_cuda_graph_get_key(cgraph)']:
    k='dense4::key_for('+expr+',cgraph)'
    one('return '+k+';','return gpu5::key_for('+k+');')
def compile_one(name,data,headers=()):
    new=out/name
    obj=out/(name+'.o')
    cmd=cc.copy()
    cmd[cmd.index(entry['file'])]=str(new)
    cmd[cmd.index('-o')+1]=str(obj)
    sig=hashlib.sha256((data+str(cmd)+''.join(p.read_text() for p in headers)).encode()).hexdigest()
    stamp=out/(name+'.sig')
    if not obj.exists() or not stamp.exists() or stamp.read_text()!=sig or os.environ.get('GPU5_FORCE'):
        print('Compiling',new,flush=True)
        new.write_text(data)
        subprocess.run(cmd,cwd=work,check=True)
        stamp.write_text(sig)
    return str(obj)
gg=compile_one('ggml-cuda.cu',graph,(here/'gpu5.cuh',lab/'stream/dense4.cuh',lab/'stream/compact.cuh',lab/'cutlass/dispatch.cuh'))
kernel=compile_one('kernel.cu',(here/'kernel.cu').read_text())
objects=shlex.split((cmake/'objects1.rsp').read_text())
objects[objects.index(old_obj)]=gg
objects[objects.index('CMakeFiles/ggml-cuda.dir/mmq.cu.o')]=str(root/'perf-kernels/mmq.cu.o')
objects[objects.index('CMakeFiles/ggml-cuda.dir/topk-moe.cu.o')]=str(root/'perf-topk/topk-moe.cu.o')
objects.extend([str(base/'cpm.cu.o'),kernel])
link=shlex.split((cmake/'link.txt').read_text())
i=link.index('@CMakeFiles/ggml-cuda.dir/objects1.rsp')
link[i:i+1]=objects
tmp=out/'libggml-cuda.so.0.new'
link[link.index('-o')+1]=str(tmp)
subprocess.run(link,cwd=work,check=True)
os.replace(tmp,out/'libggml-cuda.so.0')
print('Built',out)
if (here/'check.cpp').is_file():
    subprocess.run(['g++','-std=c++17','-O3','-I'+str(root/'partial/ggml/include'),here/'check.cpp',
                    '-L'+str(root/'build/bin'),'-lggml-cuda','-lggml-base','-o',out/'check'],check=True)
