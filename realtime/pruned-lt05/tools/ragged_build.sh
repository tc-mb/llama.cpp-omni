set -euo pipefail
cd ~/minicpm55
rt=$PWD/pruned-lt05
mkdir -p "$rt"
src=$PWD/partial/src/models
export PATH=/usr/local/cuda-12.8/bin:$PATH
python3 - <<'PY'
from pathlib import Path
import difflib,re,shlex
r=Path('pruned-lt05').resolve()
p=Path('partial/src/models/qwen35moe.cpp')
orig=p.read_text()
s=orig
pivot='    LLAMA_LOAD_LOCALS;'
assert s.count(pivot)==1
s=s.replace(pivot,pivot+"""
    // Optional, ordinary (non-LES) per-layer routed GGUF.
    const int64_t key_pruned = gguf_find_key(ml.metadata, "pruning.experts_per_layer");
    auto width_for_layer = [&](int il) -> int64_t {
        if (key_pruned < 0) {
            return n_expert;
        }
        if (moe_slot_bank_enabled() || gguf_get_kv_type(ml.metadata,key_pruned) != GGUF_TYPE_ARRAY ||
            gguf_get_arr_type(ml.metadata,key_pruned) != GGUF_TYPE_UINT32 ||
            gguf_get_arr_n(ml.metadata,key_pruned) != (size_t)n_layer || il < 0 || il >= n_layer) {
            throw std::runtime_error("pruning.experts_per_layer: expected one u32 per layer, LES is unsupported");
        }
        const auto *counts = static_cast<const uint32_t *>(gguf_get_arr_data(ml.metadata,key_pruned));
        if (counts[il] < n_expert_used || counts[il] > n_expert) {
            throw std::runtime_error("per-layer expert count out of range");
        }
        return counts[il];
    };
""")
for marker in ['auto create_routed_gate_up =','auto load_block_trunk =','auto load_block_mtp =']:
    i=s.index('{',s.index(marker))+1
    s=s[:i]+'\n        const int64_t n_expert = width_for_layer(il);'+s[i:]
a='            n_expert, n_expert_used,'
assert s.count(a)==2
s=s.replace(a,'''            model.layers[il].ffn_gate_inp->ne[1],
            std::min<int64_t>(n_expert_used,model.layers[il].ffn_gate_inp->ne[1]),''')
(r/p.name).write_text(s)
(r/'per-layer.patch').write_text(''.join(difflib.unified_diff(orig.splitlines(True),s.splitlines(True),fromfile='a/src/models/qwen35moe.cpp',tofile='b/src/models/qwen35moe.cpp')))
cmd=shlex.split(Path('build/src/CMakeFiles/llama.dir/link.txt').read_text())
idx=cmd.index('-o')
assert cmd[idx+1].endswith('/libllama.so.0.0.1')
cmd[idx+1]=str(r/'libllama.so.0')
j=next(i for i,j in enumerate(cmd) if j.endswith('/models/qwen35moe.cpp.o'))
cmd[j]=str(r/'qwen35moe.o')
(r/'link.sh').write_text(shlex.join(cmd))
PY
cd build/src
eval "$(sed -n -E 's/^CXX_(DEFINES|INCLUDES|FLAGS) = (.*)/\1="\2"/p' CMakeFiles/llama.dir/flags.make)"
g++ $DEFINES $INCLUDES $FLAGS -I"$src" -c "$rt/qwen35moe.cpp" -o "$rt/qwen35moe.o" >"$rt/build.log" 2>&1 || { head -14 "$rt/build.log"; exit 3; }
bash "$rt/link.sh"
ln -sfn libllama.so.0 "$rt/libllama.so"
cd ../..
export LD_LIBRARY_PATH="$rt:$PWD/build/bin:/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib"
ldd build/bin/llama-omni-server |grep libllama.so
ls -l "$rt"/libllama.so.0
