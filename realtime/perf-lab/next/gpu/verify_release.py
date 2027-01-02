"""Host-only checks of the release fast path. No CUDA context is created."""
from pathlib import Path
import subprocess,re
root=Path.home()/"minicpm55"
out=root/"perf-gdn5"
here=Path(__file__).resolve().parent
src=root/"partial/ggml"
binary=out/"guard_check"
subprocess.run(["g++","-O2","-std=c++17","-I"+str(src/"include"),"-I"+str(src/"src"),
                here/"guard_check.cpp","-L"+str(root/"build/bin"),"-lggml-base",
                "-Wl,-rpath,"+str(root/"build/bin"),"-o",binary],check=True)
for option in ["0","1","2","10",""]:
    subprocess.run([binary,option],check=True)

def machine_code(obj,n):
    s=subprocess.check_output(["/usr/local/cuda-12.8/bin/cuobjdump","--dump-sass",obj],text=True)
    funcs=s.split("Function : ")[1:]
    if len(funcs)!=n:raise RuntimeError(f"expected {n} kernels in {obj}")
    fn=next(f for f in funcs if "3gdnILi8ELi2" in f)
    return re.findall(r"/\* 0x([0-9a-f]{16}) \*/",fn)
code=machine_code(out/"gdn5.cu.o",1)
if len(code)<100:raise RuntimeError("invalid disassembly")
test=root/"perf-gpu5/kernel.cu.o"
if test.exists():
    if code!=machine_code(test,8):raise RuntimeError("GDN SM89 binary differs from path 8")
    print(len(code),"matching 64-bit SASS words")
lib=(out/"libggml-cuda.so.0").read_bytes()
if b"OMNI_GDN5" not in lib or any(k in lib for k in [b"OMNI_GPU5",b"gpu5_check",b"/tmp/rt5live"]):
    raise RuntimeError("unexpected release strings")
