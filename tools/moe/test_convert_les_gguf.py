import json
from types import SimpleNamespace

import numpy as np

from convert_les_gguf import GGMLQuantizationType, build_layout


def test_layout_preserves_each_expert_matrix_shape() -> None:
    # Down has the same byte count as gate/up, but its GGML dimensions are reversed.
    shapes = {"ffn_gate_exps": [8, 4], "ffn_up_exps": [8, 4], "ffn_down_exps": [4, 8]}
    families = []
    for family, ne in shapes.items():
        shape = np.array([*ne, 2], dtype=np.uint32)
        tensor = SimpleNamespace(shape=shape, n_bytes=256, tensor_type=GGMLQuantizationType.F32)
        families.append((family, tensor))

    layout = json.loads(json.dumps(build_layout({0: families}, n_expert=2, n_expert_used=1)))
    tensors = layout["layers"][0]["groups"][0]["tensors"]
    assert {t["tensor_family"]: t["ne"] for t in tensors} == shapes
