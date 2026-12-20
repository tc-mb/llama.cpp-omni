#!/usr/bin/env python3
"""Unit tests for stage_o5_llm.py (run: python -m pytest tools/omni/convert/test_stage_o5_llm.py)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from stage_o5_llm import stage_tokenizer  # noqa: E402


def make_hf_dir(root: Path, with_tokenizer_json: bool = True) -> Path:
    hf = root / "hf"
    hf.mkdir()
    if with_tokenizer_json:
        (hf / "tokenizer.json").write_text('{"model": {}}')
    (hf / "tokenizer_config.json").write_text(json.dumps({
        "auto_map": {"AutoTokenizer": [None, "tokenization_minicpmo_fast.MiniCPMOTokenizerFast"]},
        "tokenizer_class": "MiniCPMOTokenizerFast",
        "bad_token_ids": [],
        "eos_token": "<|im_end|>",
    }))
    (hf / "special_tokens_map.json").write_text("{}")
    (hf / "chat_template.jinja").write_text("{{ messages }}")
    (hf / "tokenization_minicpmo_fast.py").write_text("# custom code")
    return hf


def test_stage_tokenizer_rewrites_custom_class_to_qwen2_base(tmp_path):
    hf = make_hf_dir(tmp_path)
    out = tmp_path / "out"
    out.mkdir()

    stage_tokenizer(hf, out)

    config = json.loads((out / "tokenizer_config.json").read_text())
    assert config["tokenizer_class"] == "Qwen2TokenizerFast"
    assert "auto_map" not in config
    assert "bad_token_ids" not in config
    assert config["eos_token"] == "<|im_end|>"
    for name in ("tokenizer.json", "special_tokens_map.json", "chat_template.jinja"):
        assert (out / name).read_text() == (hf / name).read_text()
    assert not (out / "tokenization_minicpmo_fast.py").exists()


def test_stage_tokenizer_requires_tokenizer_json(tmp_path):
    hf = make_hf_dir(tmp_path, with_tokenizer_json=False)
    out = tmp_path / "out"
    out.mkdir()

    with pytest.raises(FileNotFoundError, match="tokenizer.json"):
        stage_tokenizer(hf, out)
