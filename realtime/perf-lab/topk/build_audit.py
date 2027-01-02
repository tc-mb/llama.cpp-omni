"""Build the optional host-side launch counter probe. No CUDA compiler required."""
import subprocess
from pathlib import Path

here = Path(__file__).resolve().parent
root = Path.home() / "minicpm55"
out = root / "perf-topk"
out.mkdir(exist_ok=True)
subprocess.run(["g++", "-std=c++17", "-O2", "-shared", "-fPIC", "-Wl,-z,defs",
                "-I" + str(root / "partial/include"), "-I" + str(root / "partial/ggml/include"),
                "-I" + str(root / "partial/ggml/src"),
                here / "audit.cpp", "-ldl", "-o", out / "audit.so"], check=True)
print("Built", out / "audit.so")
