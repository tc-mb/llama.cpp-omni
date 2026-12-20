#!/usr/bin/env python3
"""Cross-implementation check: C++ `test-fc-protocol --emit` vs HF `fc/o5_protocol_fsm/fsm.py`.

Usage:
  fc_protocol_reference.py --emit-only      # print HF side only
Exit codes:
  0   match
  1   mismatch (prints first diff)
  77  HF/SDK environment not found (CTest treats as skip)
Env:
  O5_HF_ROOT   HF source root (containing fc/); unset skips reference check
  O5_PYTHON    alternate interpreter (default: current)
  O5_TOKENIZER optional O5 tokenizer dir (default: O5_HF_ROOT)
No model loading; needs minicpm_o5_sdk and fc/ sources, runs on CPU.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

CASES = [
    ("listen_unit", [
        ("SYSTEM_PREFILL", "F"), ("UNIT_START", "F"), ("UNIT_PREFILL", "F"),
        ("AI_SPOKEN_SLOT_START", "F"), ("LISTEN", "M"),
        ("AI_SPOKEN_SLOT_END", "F"), ("AI_NON_SPOKEN_SLOT_START", "F"),
        ("NO_ACTION", "M"), ("AI_NON_SPOKEN_SLOT_END", "F"), ("UNIT_END", "F"),
        ("SESSION_END", "F"),
    ]),
    ("speak_turn", [
        ("SYSTEM_PREFILL", "F"), ("UNIT_START", "F"), ("UNIT_PREFILL", "F"),
        ("AI_SPOKEN_SLOT_START", "F"), ("SPEAK", "M"), ("ORDINARY", "M"),
        ("ORDINARY", "M"), ("SPOKEN_TURN_EOS", "M"), ("SPOKEN_SLOT_EOS", "M"),
        ("AI_SPOKEN_SLOT_END", "F"), ("AI_NON_SPOKEN_SLOT_START", "F"),
        ("NO_ACTION", "M"), ("AI_NON_SPOKEN_SLOT_END", "F"), ("UNIT_END", "F"),
    ]),
    ("terminal_only", [
        ("SYSTEM_PREFILL", "F"), ("UNIT_START", "F"), ("UNIT_PREFILL", "F"),
        ("AI_SPOKEN_SLOT_START", "F"), ("SPEAK", "M"),
        ("SPOKEN_TURN_EOS", "M"), ("SPOKEN_SLOT_EOS", "M"),
        ("AI_SPOKEN_SLOT_END", "F"), ("AI_NON_SPOKEN_SLOT_START", "F"),
        ("NO_ACTION", "M"), ("AI_NON_SPOKEN_SLOT_END", "F"), ("UNIT_END", "F"),
    ]),
    ("second_unit_after_open_turn", [
        ("SYSTEM_PREFILL", "F"), ("UNIT_START", "F"), ("UNIT_PREFILL", "F"),
        ("AI_SPOKEN_SLOT_START", "F"), ("SPEAK", "M"), ("ORDINARY", "M"),
        ("SPOKEN_SLOT_EOS", "M"),
        ("AI_SPOKEN_SLOT_END", "F"), ("AI_NON_SPOKEN_SLOT_START", "F"),
        ("NO_ACTION", "M"), ("AI_NON_SPOKEN_SLOT_END", "F"), ("UNIT_END", "F"),
        ("UNIT_START", "F"), ("UNIT_PREFILL", "F"), ("AI_SPOKEN_SLOT_START", "F"),
        ("LISTEN", "M"), ("AI_SPOKEN_SLOT_END", "F"), ("AI_NON_SPOKEN_SLOT_START", "F"),
    ]),
    ("tool_call", [
        ("SYSTEM_PREFILL", "F"), ("UNIT_START", "F"), ("UNIT_PREFILL", "F"),
        ("AI_SPOKEN_SLOT_START", "F"), ("LISTEN", "M"),
        ("AI_SPOKEN_SLOT_END", "F"), ("AI_NON_SPOKEN_SLOT_START", "F"),
        ("NO_ACTION", "M"), ("AI_NON_SPOKEN_SLOT_END", "F"), ("UNIT_END", "F"),
        ("UNIT_START", "F"), ("UNIT_PREFILL", "F"), ("AI_SPOKEN_SLOT_START", "F"),
        ("LISTEN", "M"), ("AI_SPOKEN_SLOT_END", "F"), ("AI_NON_SPOKEN_SLOT_START", "F"),
        ("TOOL_CALL_START", "M"), ("ORDINARY", "M"), ("ORDINARY", "M"),
        ("TOOL_CALL_END", "M"), ("NON_SPOKEN_EOS", "M"),
        ("AI_NON_SPOKEN_SLOT_END", "F"), ("UNIT_END", "F"),
    ]),
    ("budget_mid_stream", [
        ("SYSTEM_PREFILL", "F"), ("UNIT_START", "F"), ("UNIT_PREFILL", "F"),
        ("AI_SPOKEN_SLOT_START", "F"), ("LISTEN", "M"),
        ("AI_SPOKEN_SLOT_END", "F"), ("AI_NON_SPOKEN_SLOT_START", "F"),
        ("NO_ACTION", "M"), ("AI_NON_SPOKEN_SLOT_END", "F"), ("UNIT_END", "F"),
        ("UNIT_START", "F"), ("UNIT_PREFILL", "F"), ("AI_SPOKEN_SLOT_START", "F"),
        ("LISTEN", "M"), ("AI_SPOKEN_SLOT_END", "F"), ("AI_NON_SPOKEN_SLOT_START", "F"),
        ("TOOL_CALL_START", "M"), ("ORDINARY", "M"),
        ("NON_SPOKEN_BUDGET_REACHED", "F"),
        ("AI_NON_SPOKEN_SLOT_END", "F"), ("UNIT_END", "F"),
        ("UNIT_START", "F"), ("UNIT_PREFILL", "F"), ("AI_SPOKEN_SLOT_START", "F"),
        ("LISTEN", "M"), ("AI_SPOKEN_SLOT_END", "F"), ("AI_NON_SPOKEN_SLOT_START", "F"),
    ]),
    ("budget_after_close", [
        ("SYSTEM_PREFILL", "F"), ("UNIT_START", "F"), ("UNIT_PREFILL", "F"),
        ("AI_SPOKEN_SLOT_START", "F"), ("LISTEN", "M"),
        ("AI_SPOKEN_SLOT_END", "F"), ("AI_NON_SPOKEN_SLOT_START", "F"),
        ("NO_ACTION", "M"), ("AI_NON_SPOKEN_SLOT_END", "F"), ("UNIT_END", "F"),
        ("UNIT_START", "F"), ("UNIT_PREFILL", "F"), ("AI_SPOKEN_SLOT_START", "F"),
        ("LISTEN", "M"), ("AI_SPOKEN_SLOT_END", "F"), ("AI_NON_SPOKEN_SLOT_START", "F"),
        ("THINK_START", "M"), ("THINK_END", "M"),
        ("NON_SPOKEN_BUDGET_REACHED", "F"),
        ("AI_NON_SPOKEN_SLOT_END", "F"), ("UNIT_END", "F"),
        ("UNIT_START", "F"), ("UNIT_PREFILL", "F"), ("AI_SPOKEN_SLOT_START", "F"),
        ("LISTEN", "M"), ("AI_SPOKEN_SLOT_END", "F"), ("AI_NON_SPOKEN_SLOT_START", "F"),
    ]),
    ("multi_stream", [
        ("SYSTEM_PREFILL", "F"), ("UNIT_START", "F"), ("UNIT_PREFILL", "F"),
        ("AI_SPOKEN_SLOT_START", "F"), ("LISTEN", "M"),
        ("AI_SPOKEN_SLOT_END", "F"), ("AI_NON_SPOKEN_SLOT_START", "F"),
        ("NO_ACTION", "M"), ("AI_NON_SPOKEN_SLOT_END", "F"), ("UNIT_END", "F"),
        ("UNIT_START", "F"), ("UNIT_PREFILL", "F"), ("AI_SPOKEN_SLOT_START", "F"),
        ("LISTEN", "M"), ("AI_SPOKEN_SLOT_END", "F"), ("AI_NON_SPOKEN_SLOT_START", "F"),
        ("THINK_START", "M"), ("ORDINARY", "M"), ("THINK_END", "M"),
        ("TOOL_CALL_START", "M"), ("ORDINARY", "M"), ("TOOL_CALL_END", "M"),
        ("NON_SPOKEN_EOS", "M"),
        ("AI_NON_SPOKEN_SLOT_END", "F"), ("UNIT_END", "F"),
    ]),
]


def _maybe_reexec() -> None:
    try:
        import minicpm_o5_sdk  # noqa: F401
        return
    except Exception:
        pass
    candidate = os.environ.get("O5_PYTHON", "")
    if not candidate or not os.path.exists(candidate):
        return
    venv_prefix = os.path.dirname(os.path.dirname(os.path.abspath(candidate)))
    if os.path.abspath(sys.prefix) == venv_prefix:
        return
    os.execv(candidate, [candidate, *sys.argv])


def _add_hf_root() -> None:
    roots = []
    if os.environ.get("O5_HF_ROOT"):
        roots.append(os.environ["O5_HF_ROOT"])
    for root in roots:
        if os.path.isdir(os.path.join(root, "fc")):
            sys.path.insert(0, root)
            return


def reference_cases():
    from fc.o5_protocol_fsm.fsm import (Abstract, Actor, O5ProtocolFsm)
    from minicpm_o5_sdk.protocols.duplex.special_tokens import O5SpecialTokenKey as K

    symbols = {key.name: key for key in K}
    symbols.update({
        "ORDINARY": Abstract.ORDINARY,
        "SYSTEM_PREFILL": Abstract.SYSTEM_PREFILL,
        "UNIT_PREFILL": Abstract.UNIT_PREFILL,
        "SESSION_END": Abstract.SESSION_END,
    })

    def names(values):
        return sorted(getattr(value, "name", str(value)) for value in values)

    output = []
    for name, steps in CASES:
        fsm = O5ProtocolFsm()
        rows = []
        for symbol_name, actor_name in steps:
            symbol = symbols[symbol_name]
            actor = Actor.MODEL if actor_name == "M" else Actor.FRAMEWORK
            try:
                fsm.advance(symbol, actor)
            except Exception as exc:  # O5ProtocolViolation
                rows.append({
                    "sym": symbol_name,
                    "actor": "model" if actor_name == "M" else "framework",
                    "ok": False,
                    "violation": getattr(exc, "code", type(exc).__name__),
                })
                break
            opts = fsm.options()
            forced = opts.forced
            rows.append({
                "sym": symbol_name,
                "actor": "model" if actor_name == "M" else "framework",
                "ok": True,
                "phase": fsm._s.phase.value,
                "track": opts.track.value,
                "model": names(opts.model),
                "framework": names(opts.framework),
                "forced": None if forced is None else [
                    getattr(forced[0], "name", str(forced[0])), forced[1].value
                ],
            })
        output.append({"name": name, "steps": rows})
    return output


def check_token_ids(binary: str) -> str:
    """Verify the C++ literal -> id table with a real O5 tokenizer."""
    table = json.loads(subprocess.check_output([binary, "--token-ids"], text=True))
    tokenizer_dir = os.environ.get("O5_TOKENIZER") or os.environ.get("O5_HF_ROOT", "")
    if not tokenizer_dir or not os.path.isfile(os.path.join(tokenizer_dir, "tokenizer_config.json")):
        return "skipped (no O5 tokenizer)"
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return "skipped (transformers unavailable)"
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_dir, trust_remote_code=True, use_fast=True)
    for name, info in table.items():
        ids = tokenizer.encode(info["literal"], add_special_tokens=False)
        if ids != [info["id"]]:
            raise SystemExit(
                f"token id mismatch for {name}: literal={info['literal']!r} "
                f"C++={info['id']} tokenizer={ids}")
    return f"ok ({len(table)} tokens)"


def main() -> int:
    _maybe_reexec()
    _add_hf_root()

    emit_only = sys.argv[1:2] == ["--emit-only"]
    if not emit_only and len(sys.argv) < 2:
        print(__doc__)
        return 2

    try:
        expected = reference_cases()
    except ImportError as exc:
        print(f"skip: HF/SDK environment unavailable: {exc}")
        return 77

    if emit_only:
        print(json.dumps(expected, ensure_ascii=False, indent=2))
        return 0

    actual = json.loads(subprocess.check_output([sys.argv[1], "--emit"], text=True))
    if actual != expected:
        for got_case, want_case in zip(actual, expected):
            if got_case == want_case:
                continue
            print(f"case mismatch: {want_case['name']}")
            for got, want in zip(got_case.get("steps", []), want_case["steps"]):
                if got != want:
                    print("  C++:", json.dumps(got, ensure_ascii=False))
                    print("  HF :", json.dumps(want, ensure_ascii=False))
                    break
            return 1
        print(f"case count mismatch: C++={len(actual)} HF={len(expected)}")
        return 1

    token_check = check_token_ids(sys.argv[1])
    print(f"FC protocol reference check passed ({len(expected)} cases); "
          f"token ids: {token_check}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
