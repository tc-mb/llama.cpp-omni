import json
from types import SimpleNamespace

import numpy as np
import pytest

from convert_les_gguf import GGMLQuantizationType, PackError, build_layout, check_layout


def _make_layout(shapes: dict[str, list[int]],
                 types: dict[str, GGMLQuantizationType] | None = None,
                 n_bytes_map: dict[str, int] | None = None) -> dict:
    types = types or {}
    n_bytes_map = n_bytes_map or {}
    families = []
    for family, ne in shapes.items():
        qtype = types.get(family, GGMLQuantizationType.F32)
        shape = np.array([*ne, 2], dtype=np.uint32)
        n_bytes = n_bytes_map.get(family, ne[0] * ne[1] * 4 * 2)
        tensor = SimpleNamespace(shape=shape, n_bytes=n_bytes, tensor_type=qtype)
        families.append((family, tensor))
    return json.loads(json.dumps(build_layout({0: families}, n_expert=2, n_expert_used=1)))


def test_layout_preserves_each_expert_matrix_shape() -> None:
    # Down has the same byte count as gate/up, but its GGML dimensions are reversed.
    shapes = {"ffn_gate_exps": [8, 4], "ffn_up_exps": [8, 4], "ffn_down_exps": [4, 8]}
    layout = _make_layout(shapes)
    tensors = layout["layers"][0]["groups"][0]["tensors"]
    assert {t["tensor_family"]: t["ne"] for t in tensors} == shapes
    check_layout(layout, None)


def test_check_layout_accepts_legacy_and_lowercase_type() -> None:
    shapes = {"ffn_gate_exps": [256, 2], "ffn_up_exps": [256, 2], "ffn_down_exps": [256, 2]}
    # Q4_K: 256 elements = 144 bytes; 2 rows = 288 bytes per expert (32-byte aligned); 2 experts = 576 bytes.
    layout = _make_layout(
        shapes,
        types={k: GGMLQuantizationType.Q4_K for k in shapes},
        n_bytes_map={k: 576 for k in shapes},
    )
    # Match llama-quantize's ggml_type_name() casing ("q4_K").
    layout["layers"][0]["groups"][0]["tensors"][0]["type"] = "q4_K"
    # Legacy entries without "ne" remain valid.
    del layout["layers"][0]["groups"][0]["tensors"][1]["ne"]
    check_layout(layout, None)


def test_check_layout_accepts_legacy_transposed_ffn_down_non_multiple_embd() -> None:
    # Q4_K block_size=256, type_size=144; n_ff=512 (2 blocks), n_embd=384 (not a multiple of 256).
    # Real ffn_down_exps bytes per expert = (512 / 256) * 144 * 384 = 110592 (32-byte aligned); 2 experts = 221184.
    layout = _make_layout(
        {"ffn_gate_exps": [384, 512], "ffn_down_exps": [512, 384]},
        types={"ffn_gate_exps": GGMLQuantizationType.F16, "ffn_down_exps": GGMLQuantizationType.Q4_K},
        n_bytes_map={"ffn_gate_exps": 384 * 512 * 2 * 2, "ffn_down_exps": 221184},
    )
    tensors = {t["tensor_family"]: t for t in layout["layers"][0]["groups"][0]["tensors"]}
    # Legacy convert_les_gguf.py emitted [n_embd, n_ff] onto ffn_down_exps.
    tensors["ffn_down_exps"]["ne"] = [384, 512]
    check_layout(layout, None)

    # Non-ffn_down_exps families must still reject transposed unaligned dimensions.
    bad_layout = _make_layout(
        {"ffn_gate_exps": [512, 384]},
        types={"ffn_gate_exps": GGMLQuantizationType.Q4_K},
        n_bytes_map={"ffn_gate_exps": 221184},
    )
    bad_layout["layers"][0]["groups"][0]["tensors"][0]["ne"] = [384, 512]
    with pytest.raises(PackError, match="block_size"):
        check_layout(bad_layout, None)


def test_check_layout_rejects_bad_ne() -> None:
    shapes = {"ffn_gate_exps": [8, 4], "ffn_up_exps": [8, 4], "ffn_down_exps": [4, 8]}

    # Byte count mismatch
    layout = _make_layout(shapes)
    layout["layers"][0]["groups"][0]["tensors"][0]["ne"] = [16, 4]
    with pytest.raises(PackError, match="bytes_per_expert"):
        check_layout(layout, None)

    # Wrong rank / non-positive dims
    layout = _make_layout(shapes)
    layout["layers"][0]["groups"][0]["tensors"][0]["ne"] = [8, 0]
    with pytest.raises(PackError, match="invalid ne"):
        check_layout(layout, None)

    # Block alignment violation for Q4_K (block_size = 256)
    layout = _make_layout(
        {"ffn_gate_exps": [256, 2]},
        types={"ffn_gate_exps": GGMLQuantizationType.Q4_K},
        n_bytes_map={"ffn_gate_exps": 576},
    )
    layout["layers"][0]["groups"][0]["tensors"][0]["ne"] = [128, 4]
    with pytest.raises(PackError, match="block_size"):
        check_layout(layout, None)


def test_check_layout_rejects_overlaps_gaps_and_duplicate_carriers() -> None:
    shapes = {"ffn_gate_exps": [8, 4], "ffn_up_exps": [8, 4], "ffn_down_exps": [4, 8]}

    # Overlapping offsets [0, 0, 256] with 128-byte segments still sum to 384 and stay <= 384.
    layout = _make_layout(shapes)
    tensors = layout["layers"][0]["groups"][0]["tensors"]
    tensors[0]["offset_in_expert"] = 0
    tensors[1]["offset_in_expert"] = 0
    tensors[2]["offset_in_expert"] = 256
    with pytest.raises(PackError, match="overlap or leave a gap"):
        check_layout(layout, None)

    # Negative offset must be rejected.
    layout = _make_layout(shapes)
    layout["layers"][0]["groups"][0]["tensors"][0]["offset_in_expert"] = -32
    with pytest.raises(PackError, match="invalid offset/size"):
        check_layout(layout, None)

    # Duplicate carrier tensor_name across layers must be rejected.
    layout = _make_layout(shapes)
    layer1 = json.loads(json.dumps(layout["layers"][0]))
    layer1["layer"] = 1
    layout["layers"].append(layer1)
    with pytest.raises(PackError, match="duplicate carrier"):
        check_layout(layout, None)
