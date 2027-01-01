"""Build only the private CPU library for this 9900X. No changes to v7."""
import subprocess, shlex, json, shutil, difflib, os
from pathlib import Path
r=Path.home()/"minicpm55"
d=r/"perf-handoff-v9/cpu"
d.mkdir(parents=True,exist_ok=True)
here=Path(__file__).resolve().parent
base=r/"perf-hot-v7/cpu/packed6"
for dep in ['ggml-cpu.cpp','q6-vnni.h','packed-vnni.h','minicpm-vnni.h']:
    shutil.copyfile(base/dep,d/dep)
orig=(base/'ggml-cpu.c').read_text()
marker='static int ggml_cpu_try_fuse_ops('
assert orig.count(marker)==1
s=orig.replace(marker,(here/'single.h').read_text()+'\n'+marker)
marker='    if (node->op == GGML_OP_RMS_NORM) {'
assert s.count(marker)==1
s=s.replace(marker,'''    if(node_n==0 && node->op==GGML_OP_MUL_MAT_ID &&
       !cplan->abort_callback && cpu8_experts(cgraph,params)) return 3;

'''+marker)
# Read the crossover selector once before kickoff, never on the workers.
anchor="    struct ggml_cplan  * cplan;"
assert s.count(anchor)==1
s=s.replace(anchor,anchor+"\n    int h9_select;")
anchor="    ggml_graph_compute_kickoff(threadpool, n_threads);"
assert s.count(anchor)==1
s=s.replace(anchor,'''    threadpool->h9_select=-1;
    const char *selector=getenv("H9_RANK_SWITCH");
    if(selector) {
        FILE *fp=fopen(selector,"r");
        int ch=fp?fgetc(fp):0;
        if(fp)fclose(fp);
        threadpool->h9_select=(ch=='1');
    }
'''+anchor)
(d/'ggml-cpu.c').write_text(s)
(d/'cpu.diff').write_text(''.join(difflib.unified_diff(orig.splitlines(True),s.splitlines(True))))
src=r/'partial/ggml/src/ggml-cpu'
work=r/'build/ggml/src'
cmds=json.loads((r/'build/compile_commands.json').read_text())
link=shlex.split((work/'CMakeFiles/ggml-cpu.dir/link.txt').read_text())
for name in ['ggml-cpu.c','ggml-cpu.cpp']:
    e,=(x for x in cmds if x['file']==str(src/name))
    cmd=[x for x in shlex.split(e['command']) if x not in ('-fopenmp','-DGGML_USE_OPENMP')]
    cmd.insert(1,"-Werror=array-bounds")
    cmd[cmd.index(e['file'])]=str(d/name)
    pos=cmd.index('-o')+1
    assert link.count(cmd[pos])==1
    link[link.index(cmd[pos])]=cmd[pos]=str(d/(name+'.o'))
    subprocess.run(cmd,cwd=e['directory'],check=True)
target=d/'libggml-cpu.so.0'
tmp=d/'libggml-cpu.so.0.new'
link[link.index('-o')+1]=str(tmp)
subprocess.run(link,cwd=work,check=True)
deps=subprocess.check_output(['ldd','-r',tmp],text=True)
assert 'undefined symbol' not in deps and 'not found' not in deps
os.replace(tmp,target)
print(target)
