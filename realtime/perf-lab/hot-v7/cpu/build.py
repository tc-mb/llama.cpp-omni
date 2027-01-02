"""Build the v7 CPU experimental overlay from v6."""
from pathlib import Path
import difflib
import json
import os
import shlex
import shutil
import subprocess

here = Path(__file__).resolve().parent
root = Path.home() / 'minicpm55'
deployed = root/'perf-hot-v6/cpu'
out = root/'perf-hot-v7/cpu'
out.mkdir(parents=True, exist_ok=True)
src = root/'partial/ggml/src/ggml-cpu'
commands = json.loads((root/'build/compile_commands.json').read_text())
base = text = (deployed/'ggml-cpu.c').read_text()
def replace(a,b):
    global text
    if text.count(a) != 1:
        raise RuntimeError('Unexpected perf-pool sources at '+a)
    text=text.replace(a,b)

fn = 'static void ggml_compute_forward_mul_mat_id('
first,text = text.split(fn)
a = '    const bool hybrid ='
replace(a, """    const char * v7env = getenv("OMNI_V7_CPU");
    const int v7flags = v7env ? atoi(v7env) : 3;
    const bool v7 = (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K) &&
                    vec_dot_type == GGML_TYPE_Q8_K && src1->type == GGML_TYPE_F32 &&
                    n_ids==8 && (ne11==1 || ne11==n_ids) && ne12 == ne2 && ne13 == 1 &&
                    (ne00 == 2048 || ne00 == 512) && (ne01 == 512 || ne01 == 2048);
    const bool parallel_rows = (v7flags & 1) && v7 && ne11*ne12 >= nth;
    const bool fixed_chunks = (v7flags & 2) && v7 && type == GGML_TYPE_Q4_K && ne2 >= 8 && nth <= ne01/16;
"""+a)
a = '        const int64_t bs = ggml_blck_size(vec_dot_type);'
replace(a, """        if (parallel_rows) {
            // Quantize entire independent Q8_K rows instead of having every worker
            // walk all rows and most workers call from_float with zero blocks.
            for (int64_t row = ith; row < ne12*ne11; row += nth) {
                const int64_t i12 = row / ne11;
                const int64_t i11 = row % ne11;
                if (hybrid && ne11==n_ids &&
                    *(const int32_t *)((const char *) ids->data + i12*ids->nb[1] + i11*ids->nb[0]) == -1) continue;
                const float * input = (const float *)((const char *)src1->data + i12*nb12 + i11*nb11);
                from_float(input, wdata + row*nbw1,ne10);
            }
        } else {
"""+a)
a = '#endif\n    }\n\n    if (ith == 0) {\n        // initialize matrix_row_counts'
replace(a, '        }\n'+a)
replace('    for (int cur_a = ith; cur_a < n_as; cur_a += nth) {','    for (int cur_a = ith; !fixed_chunks && cur_a < n_as; cur_a += nth) {')
a = '        int chunk_size = 16;'
replace(a, """        if (fixed_chunks) {
            // One cache-line aligned slice per worker per expert. Rotate the
            // larger slices among workers. No atomic updates or per-token tiles.
            const int worker = (ith + cur_a) % nth;
            const int64_t start = (nr0/16 * worker / nth)*16;
            const int64_t end = (nr0/16 * (worker+1) / nth)*16;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__F16C__)
            if (use_vnni) {
                minicpm_q4k_chunk(dst, ids, cur_a, start, end, 0, nr1, src0_cur,
                                 matrix_rows, row_size, wdata, ne11, nb01, ne00 / QK_K);
            } else
#endif
            {
                ggml_compute_forward_mul_mat_id_one_chunk(
                    dst, src0, src1, ids, cur_a, start, end, 0, nr1,
                    src0_cur, matrix_rows, row_size, src1_cont, wdata
                );
            }
            continue;
        }
"""+a)
text = first+fn+text
(out/'ggml-cpu.c').write_text(text)
(out/'cpu.diff').write_text(''.join(difflib.unified_diff(base.splitlines(True),text.splitlines(True),
                                                        'perf-hot-v6/cpu/ggml-cpu.c','perf-hot-v7/cpu/ggml-cpu.c')))
for name in ['ggml-cpu.cpp','minicpm-vnni.h']:
    shutil.copyfile(deployed/name, out/name)
work=root/'build/ggml/src'
link=shlex.split((work/'CMakeFiles/ggml-cpu.dir/link.txt').read_text())
for name in ['ggml-cpu.c','ggml-cpu.cpp']:
    entry,=(x for x in commands if x['file']==str(src/name))
    # Keep the v5 worker pool instead of creating new OpenMP teams.
    cmd=[x for x in shlex.split(entry['command']) if x not in ('-fopenmp','-DGGML_USE_OPENMP')]
    cmd[cmd.index(entry['file'])]=str(out/name)
    obj=cmd[cmd.index('-o')+1]
    assert link.count(obj)==1
    link[link.index(obj)]=cmd[cmd.index('-o')+1]=str(out/(name+'.o'))
    subprocess.run(cmd,check=True,cwd=entry['directory'])
target=out/'libggml-cpu.so.0'
tmp=out/'libggml-cpu.so.0.new'
link[link.index('-o')+1]=str(tmp)
subprocess.run(link,check=True,cwd=work)
deps=subprocess.check_output(['ldd','-r',tmp], text=True)
if 'undefined symbol' in deps or 'not found' in deps:
    raise RuntimeError(deps)
assert ' T hot_v6_cpu_ready' in subprocess.check_output(['nm','-D',tmp], text=True)
os.replace(tmp,target)
print(target)
