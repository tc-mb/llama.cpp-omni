#!/usr/bin/env python3
"""No weights, CUDA, listening TCP port or external connection."""
from pathlib import Path
import subprocess

base = Path.home()/"minicpm55"
here = Path(__file__).resolve().parent
work = base/"perf-pipeline"
source = (work/"ws_handler.cpp").read_text()
start = source.index("static bool fc_is_upstream_event(")
end = source.index('#include "reader.inc"',start)
(work/"normalizer.inc").write_text(source[start:end])
vendor = (work/"cpp-httplib/httplib.h").read_text()
# Expose only the constructors in this test translation unit to attach an
# in-process Unix socket pair. Production sources and binaries are untouched.
anchor = "private:\n  friend class httplib::Server;\n  friend class WebSocketClient;"
assert vendor.count(anchor)==1
(work/"test_ws.hpp").write_text(vendor.replace(anchor, "public:"))
subprocess.run(["c++","-std=c++17","-O1","-pthread","-I",str(work),"-I",str(here),
                "-I",str(base/"partial/tools/server"),"-I",str(base/"partial/vendor"),
                str(here/"test_cpu.cpp"),
                str(base/"build/tools/server/CMakeFiles/llama-omni-server.dir/protocol.cpp.o"),
                "-o","test-cpu"], cwd=work,check=True)
subprocess.run([work/"test-cpu"],cwd=work,timeout=12,check=True)
