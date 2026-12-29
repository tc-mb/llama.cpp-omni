#!/usr/bin/env python3
"""Direct WebSocket (/backend) functional and edge-case tests for the O5 FC server.

Runs directly against `llama-omni-server` (`ws://<host>:<port>/backend`) without
going through gateway or worker, replaying recorded FC sessions from a testset
directory (each session directory holds session_init.json, meta.json,
events.jsonl, WAV frames and optional JPEG frames). The testset defaults to
$OMNI_FC_TESTSET, or pass --testset.

Suites:
  edge     Protocol/edge-case validation:
           - invalid JSON / legacy v3 field / invalid decode_mode / invalid decoding_policy
             -> server returns `session.closed` with diagnostic before disconnecting
           - input_mode=audio with video frame -> `input_mode_error`
           - input_mode=omni with 0 video frames -> `input_mode_error`
           - unknown tool_call_id via `input.tool_result` -> `tool_result_error`
           - direct WS `input.standalone_event` + `input.tool_result` (and delta/done)
             + graceful WS `session.close` -> `session.closed(reason="client_closed")`
           - HTTP `POST /sessions/<id>/close` -> `session.closed`
           - `decode_mode="argmax"` and `decode_mode="sampling"`
  replay   Replay one or more real FC sessions (e.g. audio / omni / standalone_event / tool_call)
           verifying unit_index monotonicity, input_id echo, tool_call -> input.tool_result loop,
           spoken audio delta output, and clean close.
  all      Run edge -> replay in sequence.

Requires: websockets (pip install websockets)
"""

from __future__ import annotations

import argparse
import array
import asyncio
import base64
import copy
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import websockets


DEFAULT_TESTSET = os.environ.get("OMNI_FC_TESTSET", "")


def wav_to_pcm_f32_b64(path: Path) -> str:
    """Read 16 kHz mono 16-bit WAV and return base64 float32 little-endian PCM."""
    with wave.open(str(path), "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, 16000):
            raise ValueError(f"Expected 16kHz mono 16-bit WAV: {path}")
        samples = array.array("h", w.readframes(w.getnframes()))
    if sys.byteorder != "little":
        samples.byteswap()
    pcm = array.array("f", (s / 32768.0 for s in samples))
    if sys.byteorder != "little":
        pcm.byteswap()
    return base64.b64encode(pcm.tobytes()).decode("ascii")


def file_to_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def load_session_init(session_dir: Path, force_input_mode: Optional[str] = None) -> Dict[str, Any]:
    """Load session_init.json and inline any relative WAV files as base64."""
    init = json.loads((session_dir / "session_init.json").read_text(encoding="utf-8"))
    init = copy.deepcopy(init)
    init.setdefault("mode", "full_duplex")
    init["fc_duplex"] = True

    if force_input_mode is not None:
        init["input_mode"] = force_input_mode
    elif not init.get("input_mode"):
        # Recorded sessions with 0000.jpg omit input_mode when gateway/worker fills it;
        # infer omni when images exist so direct /backend replay matches media.
        init["input_mode"] = "omni" if (session_dir / "0000.jpg").exists() else "audio"

    # Inline system.segments audio files
    system = init.get("system")
    if isinstance(system, dict):
        for seg in system.get("segments", []):
            if isinstance(seg, dict) and seg.get("kind") == "audio":
                audio = seg.get("audio")
                if isinstance(audio, dict) and isinstance(audio.get("data"), str):
                    rel = session_dir / audio["data"]
                    if rel.is_file():
                        audio["data"] = file_to_b64(rel)

    # Inline tts_prompt_audio if it points to a relative file
    tpa = init.get("tts_prompt_audio")
    if isinstance(tpa, dict) and isinstance(tpa.get("data"), str):
        rel = session_dir / tpa["data"]
        if rel.is_file():
            tpa["data"] = file_to_b64(rel)

    return init


def load_events_by_frame(session_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[int, List[Dict[str, Any]]]]:
    """Return (pre_frame_events, events_after_frame_idx) from events.jsonl."""
    pre: List[Dict[str, Any]] = []
    by_frame: Dict[int, List[Dict[str, Any]]] = {}
    ev_path = session_dir / "events.jsonl"
    if not ev_path.exists():
        return pre, by_frame
    for line in ev_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        frame = rec.get("frame")
        if not isinstance(frame, dict):
            continue
        after_idx = rec.get("after_frame_index", -1)
        if after_idx < 0:
            pre.append(frame)
        else:
            by_frame.setdefault(int(after_idx), []).append(frame)
    return pre, by_frame


def ws_url_from_http(base_url: str) -> str:
    p = urllib.parse.urlsplit(base_url)
    scheme = "wss" if p.scheme == "https" else "ws"
    return f"{scheme}://{p.netloc}/backend"


def http_close_session(base_url: str, session_id: str, timeout: float = 10.0) -> int:
    url = f"{base_url.rstrip('/')}/sessions/{session_id}/close"
    req = urllib.request.Request(url, data=b"{}", method="POST", headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status
    except urllib.error.HTTPError as e:
        return e.code


def check_health(base_url: str, timeout: float = 5.0) -> None:
    url = f"{base_url.rstrip('/')}/health"
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"/health returned {resp.status}")


@dataclass
class ReplayResult:
    session_name: str
    session_id: str = ""
    frames_sent: int = 0
    units_started: int = 0
    units_committed: int = 0
    spoken_text_events: int = 0
    spoken_audio_events: int = 0
    spoken_audio_bytes: int = 0
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    tool_results_sent: int = 0
    tool_events_acked: int = 0
    standalone_events_sent: int = 0
    standalone_events_acked: int = 0
    unit_latencies_ms: List[float] = field(default_factory=list)
    close_reason: str = ""
    error: str = ""
    elapsed_s: float = 0.0


async def recv_json(ws, timeout: float = 30.0) -> Optional[Dict[str, Any]]:
    try:
        raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
    except (websockets.exceptions.ConnectionClosed, asyncio.TimeoutError):
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    return json.loads(raw)


async def run_fc_session_replay(
    base_url: str,
    session_dir: Path,
    *,
    max_frames: int = 12,
    close_method: str = "ws",
    use_input_prefix: bool = True,
    use_delta_tool_result: bool = False,
    decode_mode_override: Optional[str] = None,
    generate_audio_override: Optional[bool] = None,
    extra_standalone_bytes: int = 0,
    timeout_s: float = 120.0,
) -> ReplayResult:
    """Replay a recorded FC session directly against /backend."""
    res = ReplayResult(session_name=session_dir.name)
    t_start = time.monotonic()

    meta = json.loads((session_dir / "meta.json").read_text(encoding="utf-8"))
    n_total = min(int(meta.get("n_frames", 0)), max_frames) if max_frames > 0 else int(meta.get("n_frames", 0))
    init_payload = load_session_init(session_dir)
    if decode_mode_override is not None:
        init_payload.setdefault("config", {})["decode_mode"] = decode_mode_override
    if generate_audio_override is not None:
        init_payload["generate_audio"] = generate_audio_override
    input_mode = init_payload.get("input_mode", "audio")
    pre_events, by_frame = load_events_by_frame(session_dir)

    # Pre-collect recorded tool results by tool_call_id so live tool calls can get realistic results
    recorded_results: List[Any] = []
    for ev_list in [pre_events, *by_frame.values()]:
        for ev in ev_list:
            if ev.get("type") in ("input.tool_result", "tool_result"):
                recorded_results.append(ev.get("content", {"status": "ok"}))

    ws_url = ws_url_from_http(base_url)
    unit_send_ts: Dict[str, float] = {}
    pending_tool_calls: asyncio.Queue = asyncio.Queue()
    unit_committed_ev = asyncio.Event()
    committed_count = 0
    closed_ev = asyncio.Event()
    expected_unit_idx = 0
    last_error: List[str] = []

    try:
        async with websockets.connect(ws_url, max_size=32 * 1024 * 1024, open_timeout=30) as ws:
            await ws.send(json.dumps({"type": "session.init", "payload": init_payload}))
            first = await recv_json(ws, timeout=timeout_s)
            if first is None:
                res.error = "connection closed before session.created"
                return res
            if first.get("type") != "session.created":
                res.error = f"expected session.created, got {first}"
                return res
            res.session_id = first.get("session_id", "")

            async def reader():
                nonlocal committed_count, expected_unit_idx
                while True:
                    ev = await recv_json(ws, timeout=timeout_s)
                    if ev is None:
                        closed_ev.set()
                        return
                    etype = ev.get("type", "")
                    if etype == "response.unit.started":
                        res.units_started += 1
                        uidx = ev.get("unit_index")
                        if uidx != expected_unit_idx:
                            last_error.append(f"unit_index mismatch: expected {expected_unit_idx}, got {uidx}")
                        expected_unit_idx += 1
                        res.tool_events_acked += len(ev.get("tool_events", []))
                        res.standalone_events_acked += len(ev.get("standalone_events", []))
                        iid = ev.get("input_id", "")
                        if iid in unit_send_ts:
                            res.unit_latencies_ms.append((time.monotonic() - unit_send_ts[iid]) * 1000.0)
                    elif etype == "response.unit.committed":
                        res.units_committed += 1
                        committed_count += 1
                        unit_committed_ev.set()
                    elif etype == "response.spoken.delta":
                        audio_b64 = ev.get("audio", "")
                        if isinstance(audio_b64, str) and audio_b64:
                            res.spoken_audio_events += 1
                            res.spoken_audio_bytes += len(base64.b64decode(audio_b64))
                        else:
                            res.spoken_text_events += 1
                    elif etype == "response.spoken.delta.audio":
                        res.spoken_audio_events += 1
                        audio_b64 = ev.get("audio", "")
                        if isinstance(audio_b64, str) and audio_b64:
                            res.spoken_audio_bytes += len(base64.b64decode(audio_b64))
                    elif etype == "response.tool_call.done":
                        call = dict(ev.get("call") or {})
                        if "tool_call_id" not in call and ev.get("tool_call_id"):
                            call["tool_call_id"] = ev["tool_call_id"]
                        res.tool_calls.append(call)
                        await pending_tool_calls.put(call)
                    elif etype == "session.closed":
                        res.close_reason = ev.get("reason", "")
                        closed_ev.set()
                        return

            reader_task = asyncio.create_task(reader())

            async def send_standalone(content: str, event_id: str):
                ev_type = "input.standalone_event" if use_input_prefix else "standalone_event"
                await ws.send(json.dumps({
                    "type": ev_type,
                    "content": content,
                    "event_id": event_id,
                }))
                res.standalone_events_sent += 1

            async def send_tool_result(call_id: str, content: Any):
                if use_delta_tool_result:
                    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
                    mid = max(1, len(text) // 2)
                    t_delta = "input.tool_result.delta" if use_input_prefix else "tool_result.delta"
                    t_done = "input.tool_result.done" if use_input_prefix else "tool_result.done"
                    await ws.send(json.dumps({"type": t_delta, "tool_call_id": call_id, "delta": text[:mid]}))
                    await ws.send(json.dumps({"type": t_delta, "tool_call_id": call_id, "delta": text[mid:]}))
                    await ws.send(json.dumps({"type": t_done, "tool_call_id": call_id}))
                else:
                    t_res = "input.tool_result" if use_input_prefix else "tool_result"
                    await ws.send(json.dumps({
                        "type": t_res,
                        "tool_call_id": call_id,
                        "content": content,
                    }))
                res.tool_results_sent += 1

            # Send pre-frame standalone events from recording
            for ev in pre_events:
                if ev.get("type") in ("input.standalone_event", "standalone_event"):
                    await send_standalone(ev.get("content", ""), ev.get("event_id", ""))

            # Optional oversized standalone_event injection
            if extra_standalone_bytes > 0:
                filler = "event_payload_" * (extra_standalone_bytes // 14 + 1)
                await send_standalone(filler[:extra_standalone_bytes], "big_standalone_0")

            # Stream frames
            result_idx = 0
            for idx in range(n_total):
                if closed_ev.is_set():
                    break
                # Flush any live tool calls emitted by model with tool_result
                while not pending_tool_calls.empty():
                    call = pending_tool_calls.get_nowait()
                    call_id = call.get("id") or call.get("tool_call_id") or ""
                    if call_id:
                        content = (
                            recorded_results[result_idx]
                            if result_idx < len(recorded_results)
                            else {"status": "ok", "tool": call.get("name", ""), "result": "ok"}
                        )
                        result_idx += 1
                        await send_tool_result(call_id, content)

                wav_path = session_dir / f"{idx:04d}.wav"
                jpg_path = session_dir / f"{idx:04d}.jpg"
                iid = f"input_{idx:06d}"
                inp: Dict[str, Any] = {
                    "audio": wav_to_pcm_f32_b64(wav_path),
                    "input_id": iid,
                }
                if input_mode == "omni" and jpg_path.exists():
                    inp["video_frames"] = [file_to_b64(jpg_path)]

                unit_committed_ev.clear()
                unit_send_ts[iid] = time.monotonic()
                await ws.send(json.dumps({"type": "input.append", "input": inp}))
                res.frames_sent += 1

                # Inject recorded standalone events scheduled after this frame
                for ev in by_frame.get(idx, []):
                    if ev.get("type") in ("input.standalone_event", "standalone_event"):
                        await send_standalone(ev.get("content", ""), ev.get("event_id", ""))

                # Wait for this unit to commit so tool_calls are answered promptly
                while committed_count < res.frames_sent and not closed_ev.is_set():
                    unit_committed_ev.clear()
                    try:
                        await asyncio.wait_for(unit_committed_ev.wait(), timeout=timeout_s)
                    except asyncio.TimeoutError:
                        res.error = f"timeout waiting for unit {idx} commit"
                        break
                if res.error:
                    break

            # Wait for all sent frames to commit
            deadline = time.monotonic() + timeout_s
            while not res.error and committed_count < res.frames_sent and not closed_ev.is_set():
                rem = deadline - time.monotonic()
                if rem <= 0:
                    res.error = f"timeout waiting for remaining commits ({committed_count}/{res.frames_sent})"
                    break
                unit_committed_ev.clear()
                try:
                    await asyncio.wait_for(unit_committed_ev.wait(), timeout=min(rem, 5.0))
                except asyncio.TimeoutError:
                    pass

            # Close cleanly
            if not closed_ev.is_set():
                if close_method == "ws":
                    await ws.send(json.dumps({"type": "session.close"}))
                elif close_method == "http" and res.session_id:
                    status = await asyncio.to_thread(http_close_session, base_url, res.session_id)
                    if status != 200:
                        last_error.append(f"HTTP close returned {status}")
                try:
                    await asyncio.wait_for(closed_ev.wait(), timeout=15.0)
                except asyncio.TimeoutError:
                    last_error.append("timeout waiting for session.closed")

            reader_task.cancel()
            try:
                await reader_task
            except asyncio.CancelledError:
                pass
    except Exception as exc:
        res.error = f"exception: {exc}"

    if last_error and not res.error:
        res.error = "; ".join(last_error)
    res.elapsed_s = time.monotonic() - t_start
    return res


async def run_edge_suite(base_url: str, testset: Path) -> List[Tuple[str, bool, str]]:
    """Run protocol & edge-case tests directly against /backend."""
    ws_url = ws_url_from_http(base_url)
    results: List[Tuple[str, bool, str]] = []
    sample_dir = testset / "sess_384caec4689e"
    if not sample_dir.exists():
        sample_dir = sorted(p for p in testset.iterdir() if p.is_dir())[0]
    base_init = load_session_init(sample_dir, force_input_mode="audio")
    sample_wav_b64 = wav_to_pcm_f32_b64(sample_dir / "0000.wav")
    sample_jpg_b64 = file_to_b64(sample_dir / "0000.jpg")

    async def expect_init_closed(name: str, raw_msg: str, expected_reason: str):
        try:
            async with websockets.connect(ws_url, open_timeout=15) as ws:
                await ws.send(raw_msg)
                ev = await recv_json(ws, timeout=15.0)
                ok = ev is not None and ev.get("type") == "session.closed" and ev.get("reason") == expected_reason
                results.append((name, ok, f"got={ev}"))
        except Exception as exc:
            results.append((name, False, f"exc={exc}"))

    # 1. Invalid JSON on first frame
    await expect_init_closed("edge:invalid_json_init", "{not-json", "invalid_json")

    # 2. Legacy v3 field rejected on FC init
    bad_v3 = copy.deepcopy(base_init)
    bad_v3["system_prompt"] = "legacy prompt"
    await expect_init_closed("edge:fc_reject_legacy_field", json.dumps({"type": "session.init", "payload": bad_v3}), "invalid_init")

    # 3. Invalid decode_mode rejected
    bad_dm = copy.deepcopy(base_init)
    bad_dm.setdefault("config", {})["decode_mode"] = "beam_search"
    await expect_init_closed("edge:fc_invalid_decode_mode", json.dumps({"type": "session.init", "payload": bad_dm}), "invalid_init")

    # 4. Invalid decoding_policy rejected
    bad_dp = copy.deepcopy(base_init)
    bad_dp.setdefault("config", {})["decoding_policy"] = "magic_policy"
    await expect_init_closed("edge:fc_invalid_decoding_policy", json.dumps({"type": "session.init", "payload": bad_dp}), "invalid_init")

    # 5. input_mode=audio with video frame -> input_mode_error
    try:
        async with websockets.connect(ws_url, open_timeout=15) as ws:
            init_audio = copy.deepcopy(base_init)
            init_audio["input_mode"] = "audio"
            init_audio["generate_audio"] = False
            await ws.send(json.dumps({"type": "session.init", "payload": init_audio}))
            created = await recv_json(ws, timeout=60.0)
            assert created and created.get("type") == "session.created", f"init failed: {created}"
            await ws.send(json.dumps({
                "type": "input.append",
                "input": {"audio": sample_wav_b64, "video_frames": [sample_jpg_b64], "input_id": "bad_0"},
            }))
            closed = None
            for _ in range(10):
                ev = await recv_json(ws, timeout=20.0)
                if ev is None:
                    break
                if ev.get("type") == "session.closed":
                    closed = ev
                    break
            ok = closed is not None and closed.get("reason") == "input_mode_error"
            results.append(("edge:audio_mode_rejects_image", ok, f"closed={closed}"))
    except Exception as exc:
        results.append(("edge:audio_mode_rejects_image", False, f"exc={exc}"))

    # 6. input_mode=omni with 0 video frames -> input_mode_error
    try:
        async with websockets.connect(ws_url, open_timeout=15) as ws:
            init_omni = copy.deepcopy(base_init)
            init_omni["input_mode"] = "omni"
            init_omni["generate_audio"] = False
            await ws.send(json.dumps({"type": "session.init", "payload": init_omni}))
            created = await recv_json(ws, timeout=60.0)
            assert created and created.get("type") == "session.created", f"init failed: {created}"
            await ws.send(json.dumps({
                "type": "input.append",
                "input": {"audio": sample_wav_b64, "input_id": "bad_omni_0"},
            }))
            closed = None
            for _ in range(10):
                ev = await recv_json(ws, timeout=20.0)
                if ev is None:
                    break
                if ev.get("type") == "session.closed":
                    closed = ev
                    break
            ok = closed is not None and closed.get("reason") == "input_mode_error"
            results.append(("edge:omni_mode_requires_image", ok, f"closed={closed}"))
    except Exception as exc:
        results.append(("edge:omni_mode_requires_image", False, f"exc={exc}"))

    # 7. Unknown tool_call_id via input.tool_result -> tool_result_error
    try:
        async with websockets.connect(ws_url, open_timeout=15) as ws:
            init_a = copy.deepcopy(base_init)
            init_a["generate_audio"] = False
            await ws.send(json.dumps({"type": "session.init", "payload": init_a}))
            created = await recv_json(ws, timeout=60.0)
            assert created and created.get("type") == "session.created", f"init failed: {created}"
            await ws.send(json.dumps({
                "type": "input.tool_result",
                "tool_call_id": "tc_nonexistent_999",
                "content": {"status": "ok"},
            }))
            closed = None
            for _ in range(10):
                ev = await recv_json(ws, timeout=20.0)
                if ev is None:
                    break
                if ev.get("type") == "session.closed":
                    closed = ev
                    break
            ok = closed is not None and closed.get("reason") == "tool_result_error"
            results.append(("edge:unknown_tool_call_id_input_prefix", ok, f"closed={closed}"))
    except Exception as exc:
        results.append(("edge:unknown_tool_call_id_input_prefix", False, f"exc={exc}"))

    # 8. Direct input.standalone_event + decode_mode=argmax + graceful WS session.close
    r_argmax = await run_fc_session_replay(
        base_url, sample_dir, max_frames=3, close_method="ws",
        use_input_prefix=True, decode_mode_override="argmax", generate_audio_override=False,
        extra_standalone_bytes=256,
    )
    ok_argmax = (
        not r_argmax.error
        and r_argmax.units_committed == 3
        and r_argmax.standalone_events_acked >= 1
        and r_argmax.close_reason == "client_closed"
    )
    results.append((
        "edge:argmax_input_standalone_ws_close",
        ok_argmax,
        f"units={r_argmax.units_committed}/3 sa_ack={r_argmax.standalone_events_acked} close={r_argmax.close_reason} err={r_argmax.error}",
    ))

    # 9. decode_mode=sampling (HF temp=0.7 default) + HTTP /sessions/{id}/close
    r_samp = await run_fc_session_replay(
        base_url, sample_dir, max_frames=3, close_method="http",
        use_input_prefix=True, decode_mode_override="sampling", generate_audio_override=True,
    )
    ok_samp = (
        not r_samp.error
        and r_samp.units_committed == 3
        and r_samp.close_reason != ""
    )
    results.append((
        "edge:sampling_hf_default_http_close",
        ok_samp,
        f"units={r_samp.units_committed}/3 audio_ev={r_samp.spoken_audio_events} close={r_samp.close_reason} err={r_samp.error}",
    ))

    return results


async def run_replay_suite(
    base_url: str,
    testset: Path,
    sessions: List[str],
    max_frames: int,
    use_delta: bool,
) -> List[ReplayResult]:
    out: List[ReplayResult] = []
    for name in sessions:
        sdir = testset / name
        r = await run_fc_session_replay(
            base_url,
            sdir,
            max_frames=max_frames,
            close_method="ws",
            use_input_prefix=True,
            use_delta_tool_result=use_delta,
        )
        out.append(r)
    return out


def print_replay_summary(title: str, results: List[ReplayResult]) -> bool:
    print(f"\n=== {title} ===")
    all_ok = True
    for r in results:
        ok = not r.error and r.units_committed == r.frames_sent and r.frames_sent > 0
        if not ok:
            all_ok = False
        p50 = statistics.median(r.unit_latencies_ms) if r.unit_latencies_ms else 0.0
        mx = max(r.unit_latencies_ms) if r.unit_latencies_ms else 0.0
        status = "PASS" if ok else "FAIL"
        print(
            f"  [{status}] {r.session_name}: frames={r.frames_sent} committed={r.units_committed} "
            f"tc={len(r.tool_calls)} tr_sent={r.tool_results_sent} te_ack={r.tool_events_acked} "
            f"sa_ack={r.standalone_events_acked} audio_ev={r.spoken_audio_events}({r.spoken_audio_bytes}B) "
            f"p50={p50:.0f}ms max={mx:.0f}ms close={r.close_reason} elapsed={r.elapsed_s:.1f}s"
            + (f" err={r.error}" if r.error else "")
        )
    return all_ok


async def main_async(args) -> int:
    check_health(args.url)
    testset = Path(args.testset)
    if not testset.is_dir():
        raise SystemExit(f"Testset directory not found: {testset}")

    all_ok = True

    if args.suite in ("edge", "all"):
        edge_res = await run_edge_suite(args.url, testset)
        print("\n=== Edge / Protocol Suite ===")
        for name, ok, detail in edge_res:
            if not ok:
                all_ok = False
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    if args.suite in ("replay", "all"):
        sessions = args.sessions.split(",") if args.sessions else [
            "sess_24b71dd77ce9",  # standalone_event + multi tool_call
            "sess_633fab0e3473",  # explicit input_mode=omni + tool_call
        ]
        rep = await run_replay_suite(args.url, testset, sessions, args.max_frames, args.delta_tool_result)
        if not print_replay_summary("Replay Suite", rep):
            all_ok = False

    return 0 if all_ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Direct WS /backend tests for O5 FC server")
    ap.add_argument("--url", default="http://127.0.0.1:22530", help="llama-omni-server base HTTP URL")
    ap.add_argument("--testset", default=str(DEFAULT_TESTSET),
                    help="Path to FC testset directory (default: $OMNI_FC_TESTSET)")
    ap.add_argument("--suite", choices=["edge", "replay", "all"], default="all")
    ap.add_argument("--sessions", default="", help="Comma-separated session names for replay suite")
    ap.add_argument("--max-frames", type=int, default=20, help="Max frames per session in replay suite (0=all)")
    ap.add_argument("--delta-tool-result", action="store_true", help="Send tool_result via delta+done in replay suite")
    args = ap.parse_args()
    if not args.testset:
        ap.error("--testset is required (or set OMNI_FC_TESTSET)")
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
