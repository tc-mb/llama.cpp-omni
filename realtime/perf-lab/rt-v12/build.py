"""Private v12 build. Reapply the v10 video layer onto the v8 tool runtime."""
from pathlib import Path
import subprocess,sys
here=Path(__file__).resolve().parent
root=Path.home()/'minicpm55'
out=root/'perf-rt-v12'
out.mkdir(exist_ok=True)
def edit(s,k,v):
    assert s.count(k)==1,k
    return s.replace(k,v)
def overlay(script, **subs):
    s=script.read_text()
    for k,v in subs.items():s=edit(s,k,v)
    exec(compile(s,str(script),'exec'),dict(__name__="__main__",__file__=str(script)))
src=(root/'perf-decode-v8/omni.cpp').read_text()
assert 'rt8_xml(' in src and 'rt8_argmax(' in src
overlay(here.parent/'still-v10/build.py',**{"out=root/'perf-still-v10'":"out=root/'perf-rt-v12'","base=root/'perf-hot-v6'":"base=root/'perf-decode-v8'"})
