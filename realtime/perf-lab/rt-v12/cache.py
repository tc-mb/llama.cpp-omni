"""Add one initialization-time budget to the v7 scheduler. Kernels remain v7."""
from pathlib import Path
import subprocess,os,difflib,re
here=Path(__file__).resolve().parent
root=Path.home()/'minicpm55'
out=root/'perf-rt-v12'
base=here.parent/'hot-v7/runtime'
cpu=root/'perf-hot-v7'
cu=Path('/usr/local/cuda-12.8')
original=(base/'cache.cpp').read_text()
subprocess.run(['python3','-B',str(here/'wide.py')],check=True)
caps=list(map(int,re.search(r'basecap\[27\]=\{([0-9,]+)\}',(here/'budget.hpp').read_text())[1].split(',')))
lines=lambda path:[list(map(int,row.split())) for row in path.read_text().splitlines()]
small=lines(root/'perf-hot-v6/two.tsv')
wide=lines(out/'wide.tsv')
assert len(small)==len(wide)==27*256
for l in range(27):
    assert caps[l]==sum(r[3]>=0 for r in small[l*256:l*256+256])
for a,b in zip(small,wide):
    assert (a==b if a[3]>=0 else b[3]==-1 or b[3]>=caps[a[0]])
key='        TRY(cudaMemGetInfo(&free,&total));'
assert original.count(key)==1
code='#include "budget.hpp"\n'+original.replace(key,key+r'''
        // Called once before any pointers into the arena have escaped.
        // Allow room for staging buffers and later AV compute workspaces.
        if(opt("RT12_AUTO",0)==1) {
            const std::size_t reserve=std::size_t(std::clamp(opt("RT12_RESERVE",1280),640,4096))<<20;
            bytes=rt12::shrink(table,free>reserve?free-reserve:0);
            int slots=0; for(auto &a:table)slots+=a.cap;
            fprintf(stderr,"[rt12] init_free_mib=%.1f requested_reserve_mib=%.1f slots=%d plan_mib=%.1f\n",
                free/1048576.,reserve/1048576.,slots,bytes/1048576.);
        }''')
(out/'cache.cpp').write_text(code)
(out/'cache.diff').write_text(''.join(difflib.unified_diff(original.splitlines(True),code.splitlines(True))))
subprocess.run(['g++','-std=c++17','-fPIC','-O3','-Wall','-Wextra','-I'+str(cu/'include'),'-I'+str(here),'-I'+str(base),'-c',out/'cache.cpp','-o',out/'cache.o'],check=True)
subprocess.run(['g++','-shared','-Wl,-z,defs',out/'cache.o',cpu/'gpu/hot_kernel.o','-L'+str(cu/'lib64'),'-lcudart','-Wl,-rpath,'+str(cu/'lib64'),'-o',out/'hot.new.so'],check=True)
os.replace(out/'hot.new.so',out/'libhot_v6.so')
