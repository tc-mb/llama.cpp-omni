"""Isolated SM89 comparison. No files in the deployed backend are changed."""
from pathlib import Path
import json, shlex, subprocess, os
from concurrent.futures import ThreadPoolExecutor

lab = Path(__file__).resolve().parents[1]
root = Path.home()/'minicpm55'
build = root/'build'
src = root/'partial/ggml/src/ggml-cuda'
base = root/'perf-cutlass'
out = root/'perf-imma'
out.mkdir(exist_ok=True)
def sub(s, target, replacement):
    if s.count(target)!=1:
        raise RuntimeError(target)
    return s.replace(target,replacement)

# Start with the actual unmodified DP4A + W=16 production paths.
code = (base/'ggml-cuda.cu').read_text()
target = 'static void ggml_cuda_mul_mat_id('
code = sub(code,target,'''// Microbench only. No process-wide configuration changes.
static bool cpm_test_imma() {
    const char * mode = getenv("CPM_IMMA_TEST");
    return mode && *mode=='1';
}
'''+target)
target = '                    if (cpm_mv(ctx, src0, src1, ids, dst, nullptr)) return;'
code = sub(code,target,'''                    if (cpm_test_imma() && ids && ids->ne[0]==8) {
                        ggml_cuda_mul_mat_q(ctx,src0,src1,ids,dst);
                        return;
                    }
'''+target)
target = '            if (ids && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&'
code = sub(code,target,'''            if (ids && ids->ne[0]==8 && cpm_test_imma()) return 0;
'''+target)
(out/'ggml-cuda.cu').write_text(code)
mmq = (root/'perf-kernels/mmq.cu').read_text()
overlay = (lab/'kernels/minicpm-mmq.cuh').read_text()
overlay = sub(overlay,'a.ncols_max < 9', 'a.ncols_max < (getenv("CPM_IMMA_TEST") && *getenv("CPM_IMMA_TEST")==\'1\' ? 1 : 9)')
overlay = sub(overlay, 'static bool minicpm_try_mmq(','''static thread_local int counted = 0;
extern "C" __attribute__((visibility("default"))) int cpm_mma_count() {
    int before = counted; counted = 0; return before;
}
static bool minicpm_try_mmq(''')
overlay = sub(overlay,'    const bool q4 = a.type_x == GGML_TYPE_Q4_K;', 
             '    ++counted;\n    const bool q4 = a.type_x == GGML_TYPE_Q4_K;')
(out/'minicpm-mmq.cuh').write_text(overlay)
(out/'mmq.cu').write_text(mmq)
def compile(name):
    e, = (c for c in json.loads((build/'compile_commands.json').read_text()) if c['file']==str(src/name))
    cc = shlex.split(e['command'])
    assert 'sm_89' in e['command']
    i=cc.index('-o')+1
    old=cc[i]
    cc[i]=str(out/(name+'.o'))
    cc[cc.index(e['file'])]=str(out/name)
    subprocess.run(cc+['-I'+str(src),'-I'+str(lab/'cutlass'),'-I'+str(base)],cwd=e['directory'],check=True)
    return old,cc[i],Path(e['directory'])
with ThreadPoolExecutor(2) as pool:
    objs = list(pool.map(compile,('ggml-cuda.cu','mmq.cu')))
work=objs[0][2]
cmake=work/'CMakeFiles/ggml-cuda.dir'
objects=shlex.split((cmake/'objects1.rsp').read_text())
for old,new,_ in objs:
    objects[objects.index(old)]=new
objects[objects.index('CMakeFiles/ggml-cuda.dir/topk-moe.cu.o')]=str(root/'perf-topk/topk-moe.cu.o')
objects.append(str(base/'cpm.cu.o'))
link=shlex.split((cmake/'link.txt').read_text())
ix=link.index('@CMakeFiles/ggml-cuda.dir/objects1.rsp')
link[ix:ix+1]=objects
link[link.index('-o')+1]=str(out/'libggml-cuda.new')
subprocess.run(link,cwd=work,check=True)
os.replace(out/'libggml-cuda.new',out/'libggml-cuda.so.0')
for name in ['check','dense']:
    subprocess.run(['g++','-std=c++17','-O3','-I'+str(root/'partial/ggml/include'),
        '-I'+str(root/'partial/ggml/src'),str(lab/'imma'/(name+'.cpp')),
        '-L'+str(out),'-L'+str(build/'bin'),'-Wl,-rpath-link,'+str(build/'bin'),
        '-l:libggml-cuda.so.0','-lggml-base','-ldl','-o',str(out/name)],check=True)
print('Built',out)
