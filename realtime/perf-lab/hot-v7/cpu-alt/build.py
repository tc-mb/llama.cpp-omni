"""Rebuild an isolated ggml-cpu library with bit-compatible Q6_K AVX512-VNNI."""
from pathlib import Path
import difflib, argparse, json, os, re, shlex, shutil, subprocess
here=Path(__file__).resolve().parent
root=Path.home()/'minicpm55'
args=argparse.ArgumentParser()
args.add_argument('--base',choices=['v6','v7'],default='v7')
a=args.parse_args()
src=root/'partial/ggml/src/ggml-cpu'
deployed=root/f'perf-hot-{a.base}/cpu'
out=root/'perf-hot-v7/cpu-alt'/a.base
out.mkdir(exist_ok=True,parents=True)
base=(deployed/'ggml-cpu.c').read_text()
assert base.count('#include "minicpm-vnni.h"')==1
text=base.replace('#include "minicpm-vnni.h"', '#include "minicpm-vnni.h"\n#include "q6-vnni.h"')
condition='    const bool use_vnni = mode && strcmp(mode, "1") == 0 &&'
assert text.count(condition)==1
text=text.replace(condition,'''    const char *q6opt=getenv("H7_Q6");
    const bool use_q6_vnni = q6opt && strcmp(q6opt, "1")==0 &&
        type==GGML_TYPE_Q6_K && src1->type==GGML_TYPE_F32 && vec_dot_type==GGML_TYPE_Q8_K &&
        ne00==512 && ne01==2048 && ids->ne[0]==8 && ne02>=128 && ne02<=256;
'''+condition)
text,count=re.subn(r'if \(use_vnni\) \{\s*minicpm_q4k_chunk\([^;]*;\s*\} else\s*(?=#endif)', lambda m:m.group(0).rstrip()+' '+m.group(0).replace('use_vnni','use_q6_vnni').replace('minicpm_q4k_chunk','hot7_q6_chunk'),text)
assert count>=1
commands=json.loads((root/'build/compile_commands.json').read_text())
shutil.copy2(here/'q6-vnni.h',out)
(out/'ggml-cpu.c').write_text(text)
(out/'cpu.diff').write_text(''.join(difflib.unified_diff(base.splitlines(True),text.splitlines(True))))
for name in ['ggml-cpu.cpp','minicpm-vnni.h']:
    shutil.copyfile(deployed/name,out/name)
work=root/'build/ggml/src'
link=shlex.split((work/'CMakeFiles/ggml-cpu.dir/link.txt').read_text())
for name in ['ggml-cpu.c','ggml-cpu.cpp']:
    entry,=(x for x in commands if x['file']==str(src/name))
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
deps=subprocess.check_output(['ldd','-r',tmp],text=True)
assert 'undefined symbol' not in deps and 'not found' not in deps
assert ' T hot_v6_cpu_ready' in subprocess.check_output(['nm','-D',tmp],text=True)
os.replace(tmp,target)
print('Built',target)
