from pathlib import Path
import re
m=Path(__file__).resolve().parent
x=Path.home()/'minicpm55/perf-sm-v11'
def sub(text,src,dst):
    assert text.count(src)==1,src
    return text.replace(src,dst)
s=(m.parent/'hot-v7/runtime/cache.cpp').read_text()
s=sub(s,'#include "layout.h"', '#include "layout.h"\n#include "layout.hpp"')
s=sub(s,'    const bool profile=', '    const bool trace_pairs=opt("H11_TRACE",0)==1;\n    const bool use_pairs=opt("H11_PAIR",0)==1;\n    const bool profile=')
s=sub(s,'    int offset=job->mode?PBUF:PAIRS;', '''    const int grouped=e.use_pairs && e.mode==0 && e.phase==1 ? pair_routes(*job,pairs,n,host_out) : 0;
    if(e.trace_pairs && grouped)std::fprintf(stderr,"[pair11] l=%d n=%d hot=%d pairs=%d\\n",l,n,hot,grouped);
    int offset=job->mode?PBUF:PAIRS;''')
s=sub(s,'int rc=hot_v6_launch(e.stream','int rc=sm11_launch(e.stream')
s=sub(s,'        scratch,out);','        scratch,out,grouped,3);')
(x/'cache.cpp').write_text(s)
# Reference fixture has a dense local index; each pointer names a subset of
# 64 experts drawn from the full GGUF. Index 0..31 is hot in reversed order.
h=(x/'weights.hpp').read_text()
h=sub(h, 'S=16;', 'S=64;')
h,n=re.subn(r'ids=\{[0-9,]+\}', 'ids={'+','.join(str((i*37+17)%256) for i in range(64))+'}',h)
assert n==1
(x/'mixed.hpp').write_text(h)
with (x/'mixed.tsv').open('w') as f:
    for l in range(27):
        for i in range(256):
            slot=31-i if l in (2,18) and i<32 else -1
            print(l,i,(2*576+(840 if l==2 else 576))*1024,slot,0,file=f)
