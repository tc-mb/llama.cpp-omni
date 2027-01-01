#!/usr/bin/env python3
"""Build a separate libomni.so using the existing Minicpm55 CMake object files."""
from pathlib import Path
import os
import shlex
import subprocess


root = Path.home() / "minicpm55"
src = root / "partial/tools/omni"
build = root / "build/tools/omni"
obj = build / "CMakeFiles/omni.dir"
out = root / "perf-fc"
out.mkdir(exist_ok=True)
patch = Path(__file__).with_name("fc-close.patch")
flags = {}
for line in (obj / "flags.make").read_text().splitlines():
    name, sep, value = line.partition(" = ")
    if sep:
        flags[name] = shlex.split(value)
link = shlex.split((obj / "link.txt").read_text())
if not (link.count("-o") == 1 and link.count("CMakeFiles/omni.dir/omni.cpp.o") == 1
        and link[link.index("-o")+1] == "../../bin/libomni.so"):
    raise RuntimeError("Unrecognized libomni.so CMake link command")
link[link.index("-o")+1] = str(out / "libomni.new.so")
link[link.index("CMakeFiles/omni.dir/omni.cpp.o")] = str(out / "omni.o")
subprocess.run(["patch", "--batch", "--fuzz=0", "-o", str(out/"omni.cpp"),
                str(src/"omni.cpp")], input=patch.read_bytes(), cwd=out, check=True)
code = (out/"omni.cpp").read_text()
anchor = "static bool fc_next_token(omni_context * ctx_omni,"
options = """    const omni::fc::StepOptions options = ctx_omni->fc_fsm->options();
    if (ctx_omni->fc_constrained_decoding) {
        if (const auto forced ="""
if code.count(anchor) != 1 or code.count(options) != 1:
    raise RuntimeError("Unexpected FC next token implementation")
guard = Path(__file__).with_name("no-tools.h").read_text().replace("#pragma once", "")
code = code.replace(anchor, guard + "\n" + anchor).replace(options, """    auto options = ctx_omni->fc_fsm->options();
    if (ctx_omni->fc_constrained_decoding) {
        fc_filter_unavailable_tools(options, !ctx_omni->fc_tool_schemas.empty());
        if (const auto forced =""")
(out/"omni.cpp").write_text(code)
subprocess.run([link[0], *flags["CXX_DEFINES"], *flags["CXX_INCLUDES"], *flags["CXX_FLAGS"],
                "-o", str(out/"omni.o"), "-c", str(out/"omni.cpp")], cwd=out, check=True)
subprocess.run(link, cwd=build, check=True)
os.replace(out / "libomni.new.so", out / "libomni.so")
print(out / "libomni.so")
