# Build test-only libraries whose switches are sampled at graph/frame boundaries.
from pathlib import Path
import importlib.util, subprocess, sys
p=Path(__file__).resolve().parent
x=Path.home()/'minicpm55/perf-sm-v11'
import os
reverse=os.getenv('SM11_REVERSE')=='1'
out=x/('reverse' if reverse else 'interleave')
out.mkdir(exist_ok=True)
def mod(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
spec=importlib.util.spec_from_file_location('gdn11',p/'gdn/build.py')
g=importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
g.out=out
g.replacement=mod(g.replacement,'static const bool view_enabled','const bool view_enabled')
g.main()
hot=mod((x/'cache.cpp').read_text(),'const bool use_pairs=', 'bool use_pairs=')
hot=mod(hot,'if(stage==1){','if(stage==1){e.use_pairs=opt("H11_PAIR",0)==1;')
(out/'cache.cpp').write_text(hot)
# Four Williams orders so each mode occupies each position and follows each other once.
source=(p/'probe.cpp').read_text()
source=mod(source,'const int seqs=std::getenv("SM11_TIME")?8:2;',r'''const int seqs=17*4;
    const int orders[][4]={{0,1,3,2},{1,2,0,3},{2,3,1,0},{3,0,2,1}};
    std::vector<float> reference(11*V);
''')
source=mod(source,'for(int frame=0;frame<2;frame++){',r'''const int group=seq/4;
        const int mode=orders[group%4][seq%4];
        setenv("H11_PAIR",(mode&1)?"1":"0",1);
        setenv("OMNI_GDN_VIEW",(mode&2)?"1":"0",1);
        step=group*11;
        for(int frame=mode;frame<=mode;frame++){''')
source=mod(source,'check(fwrite(v,4,V,out)==(size_t)V,"write");',r'''float *ref=reference.data()+i*V;
                if(seq%4==0)std::copy_n(v,V,ref);
                else check(!std::memcmp(ref,v,4*V),"interleaved logits mismatch");
                if(seq%4==3)check(fwrite(v,4,V,out)==(size_t)V,"write");''')
if reverse:
    source=mod(source,'orders[group%4][seq%4]', 'orders[group%4][3-seq%4]')
    source=mod(source,'step=group*11;', 'step=(group+31)*11;')
(out/'test.cpp').write_text('#include <cstring>\n'+source)
build=(p/'runtime.sh').read_text().splitlines()
cmd=[l for l in build if 'g++' in l and 'mixed.cpp' not in l]
assert len(cmd)==3
script='\n'.join(cmd).replace('$x/cache.', '$x/interleave/cache.').replace('$x/libhot_v6.new.so','$x/interleave/libhot_v6.so').replace(' probe.cpp ',' "$x/interleave/test.cpp" ').replace('"$x/probe"','"$x/interleave/probe"')
if reverse:script=script.replace('$x/interleave/', '$x/reverse/')
subprocess.run(['bash','-ec','r=$HOME/minicpm55; x=$r/perf-sm-v11; cu=/usr/local/cuda-12.8\n'+script],cwd=p,check=True)
runner=(p/'probe.sh').read_text()
runner=mod(runner,'ldd "$x/probe"',r'''export H6_LIMIT=0 H7_PROFILE=1 OMNI_GDN_VIEW_TRACE=1 H11_TRACE=0
export LD_LIBRARY_PATH="$x/interleave:$LD_LIBRARY_PATH"
f="$x/interleave/compare"
ldd "$x/probe"''').replace('"$x/probe"','"$x/interleave/probe"')
runner=mod(runner,'cd "$(dirname "$0")"','cd "'+str(p)+'"')
if reverse:runner=runner.replace('$x/interleave','$x/reverse')
(out/'run.sh').write_text(runner)
print('built interleaved comparison',out)
