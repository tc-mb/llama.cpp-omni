"""Build the compact vocabulary overlay using the v2 CUDA graph and build objects."""
from pathlib import Path
import json,shlex,subprocess,os
root=Path.home()/'minicpm55'
out=root/'perf-stream'
out.mkdir(exist_ok=True)
src=root/'partial/ggml/src/ggml-cuda'
base=root/'perf-cutlass'
entry=next(x for x in json.load(open(root/'build/compile_commands.json')) if x['file']==str(src/'ggml-cuda.cu'))
work=Path(entry['directory'])
cmake=work/'CMakeFiles/ggml-cuda.dir'
cc=shlex.split(entry['command'])
old_obj=cc[cc.index('-o')+1]
cc.extend(['-I'+str(src),'-I'+str(base/'cutlass/include'),'-I'+str(Path(__file__).resolve().parents[1]/'cutlass'),'-I'+str(base),'-I'+str(Path(__file__).resolve().parent)])
graph=(base/'ggml-cuda.cu').read_text()
def one(s,t):
    global graph
    if graph.count(s)!=1:raise RuntimeError('mismatch '+s)
    graph=graph.replace(s,t)
key='static void ggml_cuda_mul_mat('
one(key,'#include "dense4.cuh"\n'+key)
key='        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);'
one(key,'        if (dense4::short_head(ctx,src0,src1,dst)) return;\n'+key)
key='    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));'
one(key,'    if(dense4::download(*cuda_ctx,tensor,data,offset,size)) return;\n'+key)
for expr in ['ggml_cuda_graph_get_variant_key(cuda_ctx, cgraph)','ggml_cuda_graph_get_key(cgraph)']:
    one('return '+expr+';', 'return dense4::key_for('+expr+',cgraph);')
new=out/'ggml-cuda.cu'
new.write_text(graph)
gg=out/'ggml-cuda.cu.o'
cc[cc.index(entry['file'])]=str(new)
cc[cc.index('-o')+1]=str(gg)
subprocess.run(cc,cwd=work,check=True)
objects=shlex.split((cmake/'objects1.rsp').read_text())
objects[objects.index(old_obj)]=str(gg)
objects[objects.index('CMakeFiles/ggml-cuda.dir/mmq.cu.o')]=str(root/'perf-kernels/mmq.cu.o')
objects[objects.index('CMakeFiles/ggml-cuda.dir/topk-moe.cu.o')]=str(root/'perf-topk/topk-moe.cu.o')
objects.append(str(base/'cpm.cu.o'))
link=shlex.split((cmake/'link.txt').read_text())
i=link.index('@CMakeFiles/ggml-cuda.dir/objects1.rsp')
link[i:i+1]=objects
tmp=out/'libggml-cuda.so.0.new'
link[link.index('-o')+1]=str(tmp)
subprocess.run(link,cwd=work,check=True)
os.replace(tmp,out/'libggml-cuda.so.0')
print('Built dense4 CUDA')
