"""Build the v4 tool verification overlay from the local v3 build."""
from pathlib import Path
import os, shlex, subprocess
root=Path.home()/'minicpm55'
out=root/'perf-duplex'
out.mkdir(exist_ok=True)
base=root/'perf-stream/omni.cpp'
code=base.read_text()
here=Path(__file__).resolve().parent
def one(a,b):
    global code
    if code.count(a)!=1: raise RuntimeError(a)
    code=code.replace(a,b)
wire=(here.parent/'stream/wire.inc').read_text()
one("    if (row==-1 && n_vocab==FcDenseGuard::N", """    if (!logits_in) {
        fc_set_protocol_error(ctx_omni, "missing_logits", "No logits for selected FC position", false);
        return LLAMA_TOKEN_NULL;
    }
    if (row==-1 && n_vocab==FcDenseGuard::N""")
one(wire,(here/'wire.inc').read_text())
(out/'omni.cpp').write_text(code)
build=root/'build/tools/omni'
obj=build/'CMakeFiles/omni.dir'
flags={k:shlex.split(v) for line in (obj/"flags.make").read_text().splitlines() for k,sep,v in [line.partition(" = ")] if sep}
link=shlex.split((obj/'link.txt').read_text())
link[link.index('-o')+1]=str(out/'libomni.new.so')
link[link.index('CMakeFiles/omni.dir/omni.cpp.o')]=str(out/'omni.o')
subprocess.run([link[0],*flags['CXX_DEFINES'],*flags['CXX_INCLUDES'],*flags['CXX_FLAGS'],'-o',str(out/'omni.o'),'-c',str(out/'omni.cpp')],cwd=out,check=True)
subprocess.run(link,cwd=build,check=True)
os.replace(out/'libomni.new.so',out/'libomni.so')
print('built',out)
