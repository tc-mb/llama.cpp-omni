"""Optional v7 Q4_K scratch packer and 4-column dot. Builds a sibling overlay."""
import argparse, difflib, json, os, re, shlex, shutil, subprocess
from pathlib import Path
here=Path(__file__).resolve().parent
root=Path.home()/'minicpm55'
parser=argparse.ArgumentParser()
parser.add_argument('--with-q6',action='store_true',help='stack with previously built cpu-alt/v7')
a=parser.parse_args()
src=root/'partial/ggml/src/ggml-cpu'
deployed=root/'perf-hot-v7'/('cpu-alt/v7' if a.with_q6 else 'cpu')
out=root/'perf-hot-v7/cpu'/('packed6' if a.with_q6 else 'packed')
out.mkdir(exist_ok=True,parents=True)
base=text=(deployed/'ggml-cpu.c').read_text()
if a.with_q6:
    shutil.copyfile(deployed/'q6-vnni.h',out/'q6-vnni.h')
hdr=(deployed/'minicpm-vnni.h').read_text().replace('minicpm_q4k_','hot7_q4k_')
hdr=hdr.replace('const __m512i even = _mm512_shuffle_i64x2(u, w, _MM_SHUFFLE(1,0,1,0));','const __m512i even = u;')
hdr=hdr.replace('const __m512i odd  = _mm512_shuffle_i64x2(u, w, _MM_SHUFFLE(3,2,3,2));','const __m512i odd = w;')
hdr,n=re.subn(r'            const __m256i bs = .*?\n            const __m128i sums = .*?;\n',
             '            const __m128i sums = _mm_loadu_si128((const __m128i *)y[c][b].bsums);\n',hdr)
assert n==1 and 'shuffle_i64x2' not in hdr
hdr=re.sub(r'\b(y|out|acc|bias|sum)\[2\]',r'\1[4]',hdr)
assert 'dst->nb[2]' in hdr and 'dst->nb[4]' not in hdr
hdr=hdr.replace('size_t stride, int blocks) {','size_t stride, int blocks, bool wide) {')
hdr=hdr.replace('token < last; token += 2)', 'token < last;)')
hdr=hdr.replace('const int n = token + 1 < last ? 2 : 1;', 'const int n = wide && last-token>=4 ? 4 : (last-token>=2 ? 2 : 1);')
hdr=hdr.replace('        if (n == 2) {','''        token += n;
        if (n == 4) {
            for (int i = start; i < end; ++i) {
                hot7_q4k_dot((const block_q4_K *)(x + i * stride), y, out, i, blocks, 4);
            }
        } else if (n == 2) {''')
assert 'token += n;' in hdr and 'bool wide' in hdr
(out/'packed-vnni.h').write_text((here/'q4_v7.h').read_text()+hdr)
def replace(a,b):
    global text
    assert text.count(a)==1,a
    text=text.replace(a,b)
replace('#include "minicpm-vnni.h"', '#include "minicpm-vnni.h"\n#include "packed-vnni.h"')
replace('const int v7flags = v7env ? atoi(v7env) : 3;', 'const int v7flags = v7env ? atoi(v7env) : 1;')
a='    const bool fixed_chunks = '
replace(a,'''    const char *v7vnni=getenv("GGML_CPU_MINICPM_VNNI");
    const bool swizzle = (v7flags & 4) && parallel_rows &&
        v7vnni && strcmp(v7vnni, "1")==0 && type==GGML_TYPE_Q4_K && ne02>=128 && ne02<=256 &&
        ((ne00==2048 && ne01==512) || (ne00==512 && ne01==2048));
'''+a)
a='                from_float(input, wdata + row*nbw1,ne10);'
fixup='''
                // Zero Q8_K blocks need no correction. Some quantizers skip
                // bsums for those blocks, so initialize it before SIMD reads.
                block_q8_K *q8row = (block_q8_K *)BUF;
                for(int64_t k=0; k<LEN/QK_K; ++k) {
                    if(q8row[k].d==0.0f) memset(q8row[k].bsums,0,sizeof(q8row[k].bsums));
                }'''
replace(a,a+fixup.replace('BUF','(wdata+row*nbw1)').replace('LEN','ne10')+'''
                if(swizzle) hot7_pack_q8((block_q8_K *)(wdata+row*nbw1), ne10/QK_K);''')
a='                        from_float((const float *) src1_row, wdata_row, ne10_block_size);'
head,sep,tail=text.rpartition(a)
assert sep and 'const bool parallel_rows' in head and 'if (hybrid)' in tail
text=head+sep+'\n                        if(v7 && ne10_block_size>0) {'+fixup.replace(
    'BUF','wdata_row').replace('LEN','ne10_block_size')+'\n                        }'+tail
def fast(m):
    original=m.group(0)
    packed=original.replace('if (use_vnni)','if (swizzle)').replace('minicpm_q4k_chunk','hot7_q4k_chunk').replace('ne00 / QK_K);','ne00 / QK_K, (v7flags & 8) != 0);')
    assert 'v7flags & 8' in packed
    return packed+' else '+original
text,n=re.subn(r'if \(use_vnni\) \{\s*minicpm_q4k_chunk\([^;]*;\s*\}',fast,text)
assert n==2
commands=json.loads((root/'build/compile_commands.json').read_text())
(out/'ggml-cpu.c').write_text(text)
(out/'cpu.diff').write_text(''.join(difflib.unified_diff(base.splitlines(True),text.splitlines(True),
                                                        'input/ggml-cpu.c','output/ggml-cpu.c')))
for name in ['ggml-cpu.cpp','minicpm-vnni.h']:
    shutil.copyfile(deployed/name, out/name)
if os.environ.get('PREPARE_ONLY') == '1': raise SystemExit
work=root/'build/ggml/src'
link=shlex.split((work/'CMakeFiles/ggml-cpu.dir/link.txt').read_text())
for name in ['ggml-cpu.c','ggml-cpu.cpp']:
    entry,=(x for x in commands if x['file']==str(src/name))
    # Keep the v5 worker pool instead of creating new OpenMP teams.
    cmd=[x for x in shlex.split(entry['command']) if x not in ('-fopenmp','-DGGML_USE_OPENMP')]
    cmd.insert(1,"-Werror=array-bounds")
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
