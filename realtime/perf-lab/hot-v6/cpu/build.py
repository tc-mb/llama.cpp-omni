"""Build the v6 private CPU overlay from the deployed perf-pool sources."""
from pathlib import Path
import difflib
import json
import os
import shlex
import shutil
import subprocess

here = Path(__file__).resolve().parent
root = Path.home() / 'minicpm55'
deployed = root/'perf-pool'
out = root/'perf-hot-v6/cpu'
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
replace(fn, '''// Only the matching private scheduler supplies the sentinel and its tensor tag.
__attribute__((visibility("default"))) int hot_v6_cpu_ready(void);
int hot_v6_cpu_ready(void) { return 6; }

''' + fn)
a='    const int n_as  = ne02;       // n_expert'
replace(a,a+'''
    const bool hybrid = ids->name[0] == 'v' && strcmp(ids->name, "v6_cold_ids") == 0;
    if (hybrid) {
        GGML_ASSERT(ids->type == GGML_TYPE_I32 && n_ids == 8 &&
                    ids->ne[1] == ne2 && ne1 == n_ids && ne3 == 1 &&
                    (ne11 == 1 || ne11 == n_ids) && ne12 == ne2 && ne13 == 1 &&
                    dst->type == GGML_TYPE_F32 && nb1 >= (size_t)ne0 * nb0 &&
                    nb2 >= (size_t)n_ids * nb1);
        // Initialize masked rows in parallel before the grouping barrier. The
        // downstream GLU reads the complete gate/up tensors, including hot rows.
        for (int64_t row = ith; row < ne2*n_ids; row += nth) {
            const int64_t t = row/n_ids;
            const int r = row%n_ids;
            const int32_t idx = *(const int32_t *) ((const char *) ids->data + t*ids->nb[1] + r*ids->nb[0]);
            if (idx == -1) {
                memset((char *) dst->data + t*nb2 + r*nb1, 0, ne0*nb0);
            }
        }
    }''')
a='                    int64_t ne10_block_start = (ith * ne10/bs) / nth;'
first,text = text.split(fn)
replace(a,'''                    // Down-projection rows are rank-specific. There is no
                    // consumer of a skipped rank in the packed work buffer.
                    if (hybrid && ne11 == n_ids &&
                        *(const int32_t *)((const char *) ids->data + i12*ids->nb[1] + i11*ids->nb[0]) == -1) {
                        continue;
                    }
'''+a)
text = first+fn+text
a='                assert(i02 >= 0 && i02 < n_as);'
replace(a,'''                if (hybrid) {
                    if (i02 == -1) continue;
                    GGML_ASSERT(i02 >= 0 && i02 < n_as);
                }
'''+a)
(out/'ggml-cpu.c').write_text(text)
(out/'cpu.diff').write_text(''.join(difflib.unified_diff(base.splitlines(True),text.splitlines(True),
                                                        'perf-pool/ggml-cpu.c','perf-hot-v6/cpu/ggml-cpu.c')))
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
