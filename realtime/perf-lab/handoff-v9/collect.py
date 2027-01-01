"""Archive terminal timing and GPU samples. Keep model prompts out of the logs."""
import sys, re, shutil
from pathlib import Path
d=Path(__file__).resolve().parent/'results'
w=Path.home()/'minicpm55/perf-handoff-v9'
tag, split=sys.argv[1],int(sys.argv[2])
assert re.fullmatch('[a-z0-9]+',tag) and 27<=split<=40
shutil.copy(w/(tag+'.csv'),d/(tag+'.csv'))
data=(w/(tag+'.log')).read_text(errors='replace').splitlines()
keep=re.compile(r'hot[67]|\[h9\]|\[rt8\]|\[wire\]|\[cpu8\]|\[CPM graph\]|CUDA error|\[prof\] (encoder|llm prefill|llm decode)|omni_models_load: LLM loaded')
(d/(tag+'.log')).write_text(f'profile -ncmoe {split}\n'+''.join(x+'\n' for x in data if keep.search(x)))
