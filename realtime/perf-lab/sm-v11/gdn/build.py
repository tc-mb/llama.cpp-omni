"""WSL only. Build a private libllama using the installed build's objects.

OMNI_GDN_VIEW=1 enables the one-slot decode path for the lifetime of the process.
OMNI_GDN_VIEW_TRACE=1 reports graph construction, not CUDA graph replay counts.
Use --check to validate the source and build inputs without writing or compiling.
"""
import argparse
import difflib
import json
from pathlib import Path
import shlex
import subprocess

root = Path.home() / "minicpm55"
build = root / "build"
source = root / "partial/src/models/qwen35moe.cpp"
out = root / "perf-sm-v11/gdn"
anchor = "    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);"
replacement = r'''    // The sole physical slot is always the source in this case. Keep build_rs
    // for clearing, input bookkeeping, and extra rows. Do not call s_copy()
    // here because reading a rollback index may consume it.
    static const bool view_enabled = [] {
        const char * p = std::getenv("OMNI_GDN_VIEW");
        return p && std::strcmp(p, "1") == 0;
    }();
    static const bool view_trace = [] {
        const char * p = std::getenv("OMNI_GDN_VIEW_TRACE");
        return p && std::strcmp(p, "1") == 0;
    }();
    const bool identity_slot =
        n_seq_tokens == 1 && n_seqs == 1 && cparams.fused_gdn_ar &&
        cparams.n_seq_max == 1 && cparams.n_rs_seq == 0 &&
        mctx_cur->get_size() == 1 && mctx_cur->get_n_rs() == 1 &&
        mctx_cur->get_head() == 0 && mctx_cur->get_rs_z() == -1 &&
        head_v_dim == 128 && num_v_heads == 32;
    auto fetch_state = [&](ggml_context * c, ggml_tensor * rows, ggml_tensor * ids) -> ggml_tensor * {
        const bool eligible = identity_slot && rows->type == GGML_TYPE_F32 &&
            rows->ne[0] == 128*128*32 && ggml_nrows(rows) == 1 && ggml_is_contiguous(rows) &&
            ids->type == GGML_TYPE_I32 && ggml_nelements(ids) == 1;
        const bool hit = view_enabled && eligible;
        if (view_trace && il == 0) {
            std::fprintf(stderr,
                "[gdn11] graph layer=%d tokens=%lld seqs=%lld max=%u snapshots=%u slots=%u "
                "n_rs=%u head=%u rs_z=%d rows=%lld width=%lld fused=%d eligible=%d view=%d\n",
                il, (long long)n_seq_tokens, (long long)n_seqs, cparams.n_seq_max, cparams.n_rs_seq,
                mctx_cur->get_size(), mctx_cur->get_n_rs(), mctx_cur->get_head(), mctx_cur->get_rs_z(),
                (long long)ggml_nrows(rows), (long long)rows->ne[0], int(cparams.fused_gdn_ar),
                int(eligible), int(hit));
        }
        // This reshape aliases the persistent FP32 input only. GDN writes a
        // separate result. The original dependent copy-back is unchanged.
        return hit ? rows : ggml_get_rows(c, rows, ids);
    };
    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs, fetch_state);'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    original = source.read_text()
    if original.count(anchor) != 1:
        raise RuntimeError("qwen35moe state loading changed")
    code = "#include <cstdio>\n" + original.replace(anchor, replacement)
    commands = json.loads((build / "compile_commands.json").read_text())
    entry, = [e for e in commands if Path(e["file"]) == source]
    cwd = Path(entry["directory"])
    cc = shlex.split(entry["command"])
    link = shlex.split((cwd / "CMakeFiles/llama.dir/link.txt").read_text())
    obj = cc[cc.index("-o") + 1]
    if link.count(obj) != 1 or "-Wl,-soname,libllama.so.0" not in link:
        raise RuntimeError("unexpected libllama link command")
    reused = [cwd / arg for arg in link if arg.endswith(".o") and arg != obj]
    if not reused or not all(p.is_file() for p in reused):
        raise RuntimeError("missing CMake objects")
    if source.stat().st_mtime_ns > (cwd / obj).stat().st_mtime_ns:
        raise RuntimeError("source newer than baseline object")
    new_obj = str(out / "qwen35moe.cpp.o")
    cc[cc.index(obj)] = new_obj
    cc[cc.index(str(source))] = str(out / source.name)
    cc.insert(1, "-I" + str(source.parent))
    link[link.index(obj)] = new_obj
    tmp_so = out / "libllama.new.so"
    link[link.index("-o") + 1] = str(tmp_so)
    print(f"reusing {len(reused)} objects, private output {out}", flush=True)
    if args.check:
        return
    out.mkdir(parents=True, exist_ok=True)
    (out / source.name).write_text(code)
    (out / "gdn.diff").write_text("".join(difflib.unified_diff(
        original.splitlines(True), code.splitlines(True), str(source), str(out / source.name))))
    subprocess.run(cc, cwd=cwd, check=True)
    subprocess.run(link, cwd=cwd, check=True)
    tmp_so.replace(out / "libllama.so.0")
    print("built", out / "libllama.so.0")


if __name__ == "__main__":
    main()
