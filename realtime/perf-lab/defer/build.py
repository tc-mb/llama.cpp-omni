"""O5 duplex FC-only overlay. Keep a separate copy of the original FC library."""
from pathlib import Path
import os, shlex, subprocess

root = Path.home() / "minicpm55"
out = root / "perf-defer"
out.mkdir(exist_ok=True)
code = (root/"perf-fc/omni.cpp").read_text()
def replace(old,new):
    global code
    if code.count(old) != 1:
        raise RuntimeError(old)
    code = code.replace(old,new)

replace("static bool fc_eval_with_boundary(", """
static bool fc_defer_no_action(omni_context *, llama_token, llama_token, llama_token);
static bool fc_eval_with_boundary(""")
replace("    int8_t outputs[] = {0, 0, 1};", """
    if (!spoken && symbol == Sym::NoAction && fc_defer_no_action(c,id,a,b)) {
        ++c->n_past;
        prefilled = true; // fc_feed_framework_token records the two reserved positions
        return true;
    }
    int8_t outputs[] = {0, 0, 1};""")
anchor = "static bool duplex_init_emb_cache(omni_context * ctx_omni) {"
replace(anchor,Path(__file__).with_name("no-action.inc").read_text()+"\n"+anchor)
replace("""        if (it == dup->emb_cache.token_emb.end()) {
            dup->deferred_tokens.clear();
            return O5FusedPrefill::NOT_USED;""","""        if (it == dup->emb_cache.token_emb.end()) {
            // Retain token IDs for the multi-step prefill fallback.
            return O5FusedPrefill::NOT_USED;""")
(out/"omni.cpp").write_text(code)
build = root/"build/tools/omni"
obj = build/"CMakeFiles/omni.dir"
flags = {k:shlex.split(v) for line in (obj/"flags.make").read_text().splitlines()
         for k,sep,v in [line.partition(" = ")] if sep}
link = shlex.split((obj/"link.txt").read_text())
link[link.index("-o")+1] = str(out/"libomni.new.so")
link[link.index("CMakeFiles/omni.dir/omni.cpp.o")] = str(out/"omni.o")
subprocess.run([link[0],*flags["CXX_DEFINES"],*flags["CXX_INCLUDES"],*flags["CXX_FLAGS"],
                "-o",str(out/"omni.o"),"-c",str(out/"omni.cpp")],cwd=out,check=True)
subprocess.run(link,cwd=build,check=True)
os.replace(out/"libomni.new.so",out/"libomni.so")
print("Built",out)
