"""Independent v4 + SM89 GDN prefill build. No lab selector or test exports."""
from pathlib import Path
import json,os,shlex,subprocess
root=Path.home()/'minicpm55'
out=root/'perf-gdn5'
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
    if graph.count(s)!=1:raise RuntimeError('v4 source mismatch '+s)
    graph=graph.replace(s,t)
key='#include "dense4.cuh"'
one(key,key+'\n#include "gdn5.cuh"')
key='            ggml_cuda_op_gated_delta_net(ctx, dst);'
one(key,'            if (gdn5::try_gdn(ctx,dst)) break;\n'+key)
# Share the measured CUDA template verbatim, instantiate only path 8.
code=(here/'kernel.cu').read_text()
marker='void launch(ggml_backend_cuda_context &ctx,ggml_tensor *out,int which)'
if code.count(marker)!=1 or code.count('case 8:RUN(8,2);')!=1:
    raise RuntimeError('unexpected measured kernel source')
kernel=code.split(marker)[0].replace('namespace gpu5 {','namespace gdn5 {')+r'''
void launch(ggml_backend_cuda_context &ctx,ggml_tensor *out){
    auto **x=out->src;
    gdn<8,2><<<dim3(4,32),dim3(32,4),0,ctx.stream()>>>(
        (const float*)x[0]->data,(const float*)x[1]->data,(const float*)x[2]->data,
        (const float*)x[3]->data,(const float*)x[4]->data,(const float*)x[5]->data,
        (float*)out->data,x[2]->ne[2],x[0]->nb[2]/4,x[2]->nb[2]/4,1.0f/sqrtf(128.0f));
    CUDA_CHECK(cudaGetLastError());
}
}
'''
def compile_one(name,data):
    new=out/name
    obj=out/(name+'.o')
    cmd=cc.copy()
    cmd[cmd.index(entry['file'])]=str(new)
    cmd[cmd.index('-o')+1]=str(obj)
    print('Compiling',new,flush=True)
    new.write_text(data)
    subprocess.run(cmd,cwd=work,check=True)
    return str(obj)
gg=compile_one('ggml-cuda.cu',graph)
op=compile_one('gdn5.cu',kernel)
objects=shlex.split((cmake/'objects1.rsp').read_text())
objects[objects.index(old_obj)]=gg
objects[objects.index('CMakeFiles/ggml-cuda.dir/mmq.cu.o')]=str(root/'perf-kernels/mmq.cu.o')
objects[objects.index('CMakeFiles/ggml-cuda.dir/topk-moe.cu.o')]=str(root/'perf-topk/topk-moe.cu.o')
objects.extend([str(base/'cpm.cu.o'),op])
link=shlex.split((cmake/'link.txt').read_text())
i=link.index('@CMakeFiles/ggml-cuda.dir/objects1.rsp')
link[i:i+1]=objects
tmp=out/'libggml-cuda.so.0.new'
link[link.index('-o')+1]=str(tmp)
subprocess.run(link,cwd=work,check=True)
os.replace(tmp,out/'libggml-cuda.so.0')
print('Built',out)
