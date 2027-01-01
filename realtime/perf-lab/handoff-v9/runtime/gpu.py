"""Expose the current ggml CUDA stream to the matching private scheduler."""
from pathlib import Path
import json,os,shlex,subprocess
root=Path.home()/'minicpm55'
out=root/'perf-handoff-v9/gpu'
out.mkdir(exist_ok=True)
here=Path(__file__).resolve().parent
lab=here.parent.parent
here=lab/"next/gpu"
src=root/'partial/ggml/src/ggml-cuda'
base=root/'perf-cutlass'
entry=next(x for x in json.load(open(root/'build/compile_commands.json')) if x['file']==str(src/'ggml-cuda.cu'))
work=Path(entry['directory'])
cmake=work/'CMakeFiles/ggml-cuda.dir'
cc=shlex.split(entry['command'])
old_obj=cc[cc.index('-o')+1]
cc.extend('-I'+str(p) for p in (src,base/'cutlass/include',lab/'cutlass',base,lab/'stream',here))

graph=(root/'perf-gdn5/ggml-cuda.cu').read_text()
import sys
sys.path.insert(0,str(lab/"handoff-v9/graph"))
from inject import inject
graph=inject(graph)
graph+=r'''
extern "C" __attribute__((visibility("default"))) void *h9_stream(ggml_backend_t backend) {
    auto *ctx=static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx->device);
    return (void *)ctx->stream();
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
op=str(root/'perf-gdn5/gdn5.cu.o')
assert Path(op).exists()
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
