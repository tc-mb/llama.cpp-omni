#!/usr/bin/env python3
"""Unit tests for experts.py (run: python -m pytest tools/moe/test_experts.py)."""

import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).parent / "experts.py"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
from gguf import GGUFWriter  # noqa: E402

N_EXPERT = 4


def make_moe_gguf(path: Path) -> None:
    writer = GGUFWriter(str(path), "qwen35moe")
    writer.add_uint32("qwen35moe.expert_count", N_EXPERT)
    writer.add_uint32("qwen35moe.expert_used_count", 2)
    rng = np.random.default_rng(0)
    for il in range(2):
        for family in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            # numpy (expert, rows, cols) -> GGUF shape [cols, rows, expert]
            writer.add_tensor(f"blk.{il}.{family}.weight", rng.standard_normal((N_EXPERT, 2, 8), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)


def test_verify_accepts_extracted_experts_and_rejects_corruption(tmp_path: Path) -> None:
    model = tmp_path / "moe.gguf"
    experts = tmp_path / "experts"
    make_moe_gguf(model)

    extracted = run("extract", "--model", str(model), "--out-dir", str(experts))
    assert extracted.returncode == 0, extracted.stderr

    verified = run("verify", "--model", str(model), "--experts", str(experts))
    assert verified.returncode == 0, verified.stderr
    assert "verified 6 tensors (metadata and bytes)" in verified.stdout

    layer = experts / "layer_001.bin"
    data = bytearray(layer.read_bytes())
    data[-1] ^= 0xFF
    layer.write_bytes(bytes(data))

    corrupted = run("verify", "--model", str(model), "--experts", str(experts))
    assert corrupted.returncode != 0
    assert "byte mismatch for 'blk.1.ffn_down_exps.weight' expert 3" in corrupted.stderr
