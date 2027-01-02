#!/usr/bin/env python3
"""Build the opt-in HTTP libgomp fix, without touching the original build."""
from pathlib import Path
import os
import shlex
import subprocess

root = Path.home() / "minicpm55"
src = root / "partial/tools/server/ws_handler.cpp"
build = root / "build/tools/server"
obj = build / "CMakeFiles/llama-omni-server.dir"
out = root / "perf-fc/http"
out.mkdir(parents=True, exist_ok=True)
code = src.read_text()
for before, after in [
    ('#include "ws_handler.h"', '#include "ws_handler.h"\n#include "release_omp.h"'),
    ('    omni_context * octx = nullptr;\n    {\n        std::lock_guard<std::mutex> lock(octx_mutex);',
     '    InitTeam init_team(parsed_init.fc_duplex && !parsed_init.use_tts);\n'
     '    omni_context * octx = nullptr;\n    {\n        std::lock_guard<std::mutex> lock(octx_mutex);'),
    ('    init_prefill_ms = elapsed_ms(t_voice_prefill);',
     '    init_team.release();\n    init_prefill_ms = elapsed_ms(t_voice_prefill);'),
]:
    if code.count(before) != 1:
        raise RuntimeError("Unrecognized ws_handler.cpp anchor: " + before)
    code = code.replace(before, after)
(out / "ws_handler.cpp").write_text(code)
flags = {}
for line in (obj / "flags.make").read_text().splitlines():
    name, sep, value = line.partition(" = ")
    if sep:
        flags[name] = shlex.split(value)
link = shlex.split((obj / "link.txt").read_text())
target = "CMakeFiles/llama-omni-server.dir/ws_handler.cpp.o"
if not (link.count("-o") == 1 and link.count(target) == 1
        and link[link.index("-o")+1] == "../../bin/llama-omni-server"):
    raise RuntimeError("Unrecognized CMake link command")
link[link.index("-o")+1] = str(out / "server.new")
link[link.index(target)] = str(out / "ws_handler.o")
here = Path(__file__).resolve().parent
subprocess.run([link[0], *flags["CXX_DEFINES"], *flags["CXX_INCLUDES"], *flags["CXX_FLAGS"],
                "-I",str(here),"-o","ws_handler.o","-c","ws_handler.cpp"], cwd=out, check=True)
subprocess.run([*link, "-lgomp"], cwd=build, check=True)
os.replace(out / "server.new", out / "llama-omni-server")
print(out / "llama-omni-server")
