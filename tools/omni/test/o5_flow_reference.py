#!/usr/bin/env python3
"""Export FP32/10-step flow caches, noise and mel for O5 T2W alignment."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "gguf-py"))
sys.path.insert(0, str(REPO / "tools/omni/convert"))
import gguf
from convert_o5_t2w import packed_cache as packed


def write_cache(writer, prefix, cache):
    for name, value in packed(cache).items():
        writer.add_tensor(prefix + name, value)


def export(args):
    sys.path.insert(0, str(args.reference / "extras/minicpmo-utils/src"))
    from stepaudio2.token2wav import _load_config, Token2wav
    torch.set_num_threads(8)
    torch.manual_seed(314159)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
    assets = args.reference / "hf/assets/token2wav_causal_vocoder"
    flow = _load_config(assets / "flow.yaml")["flow"].float().to(device).eval()
    flow.load_state_dict(torch.load(assets / "flow.pt", map_location="cpu", weights_only=True), strict=True)
    wrapper = object.__new__(Token2wav)
    wrapper.flow = flow
    noise = flow.decoder.rand_noise
    args.output.mkdir(parents=True, exist_ok=True)
    fixture = gguf.GGUFWriter(args.output / "flow-fixture.gguf", "o5_flow_fixture")
    if args.vocoder:
        from o5_t2w_reference import load_reference_vocoder, make_bounded_vocoder
        wrapper.hift = load_reference_vocoder(args.reference, args.device)
        wrapper.bounded_vocoder = make_bounded_vocoder(wrapper.hift, args.fp32_vocoder)
        fixture.add_string("fixture.vocoder_precision", "float32" if args.fp32_vocoder else "float64")
        wrapper.source_cache_len = 3840
        source_noise = torch.rand(1, 640 * 480, 9, device=device)
        wrapper.hift.m_source.l_sin_gen.sine_waves = source_noise
        fixture.add_tensor("source_noise", source_noise.squeeze(0).cpu().numpy())
    tokens = torch.randint(0, 6561, (1, 20), device=device, dtype=torch.int32)
    prompt_tokens = torch.cat([tokens, tokens[:, :3]], dim=1)
    prompt_mel = torch.randn(1, 40, 80, device=device) * 1.5 - 4
    spk = torch.randn(1, 192, device=device)
    with torch.inference_mode():
        base = flow.setup_cache(prompt_tokens, prompt_mel, spk, n_timesteps=10)
        base = {name: value.clone() for name, value in base.items()}
        cache = gguf.GGUFWriter(args.output / "prompt_cache.gguf", "t2w_prompt_cache")
        cache.add_tensor("prompt_cache.spk_cb", spk.cpu().numpy())
        write_cache(cache, "prompt_cache.", base)
        cache.write_header_to_file()
        cache.write_kv_data_to_file()
        cache.write_tensors_to_file()
        cache.close()
        fixture.add_tensor("prompt.tokens", prompt_tokens.flatten().cpu().numpy())
        fixture.add_tensor("prompt.mel", prompt_mel.squeeze(0).cpu().numpy())
        fixture.add_tensor("prompt.spk", spk.flatten().cpu().numpy())
        fixture.add_tensor("prompt.noise", noise[:, :, :40].squeeze(0).cpu().numpy())
        schedules = [[(n, True)] for n in (1, 2, 3, 4, 9, 10, 25, 27, 28)]
        schedules += [[(4, False)]]
        schedules += [[(n, False), (3, True)] for n in (9, 10, 25, 27, 28)]
        schedules += [[(28, False)] * 8 + [(3, True)]]
        for index, schedule in enumerate(schedules):
            wrapper.stream_cache = {name: value.clone() for name, value in base.items()}
            if args.vocoder:
                wrapper.bounded_vocoder.reset()
                wrapper.hift_cache_dict = wrapper.bounded_vocoder.cache
                wrapper.hift_cache_dict["first_chunk"] = torch.ones(1, dtype=torch.long)
            for call, (count, final) in enumerate(schedule):
                current = torch.randint(0, 6561, (1, count), device=device, dtype=torch.int32)
                offset = wrapper.stream_cache["estimator_att_cache"].shape[4]
                frames = (count if final else count - 3) * 2
                tag = f"case.{index}.{call}."
                fixture.add_tensor(tag + "tokens", current.flatten().cpu().numpy())
                fixture.add_tensor(tag + "noise", noise[:, :, offset:offset + frames].squeeze(0).cpu().numpy())
                mel, wrapper.stream_cache = flow.inference_chunk(current, spk, wrapper.stream_cache, final, 10)
                wrapper._trim_estimator_cache(40)
                wrapper._trim_conformer_cache(40)
                fixture.add_tensor(tag + "mel", mel.squeeze(0).cpu().numpy())
                fixture.add_bool(tag + "final", final)
                if args.vocoder:
                    pcm = wrapper._stream_vocode(mel, final)
                    fixture.add_tensor(tag + "phase", wrapper.hift_cache_dict["phase"].flatten().cpu().numpy())
                    cached_source = wrapper.hift_cache_dict["source"]
                    if cached_source.numel():
                        fixture.add_tensor(tag + "source", cached_source.flatten().cpu().numpy())
                    if pcm.numel():
                        fixture.add_tensor(tag + "pcm", pcm.flatten().cpu().numpy())
                if (index == 0 or index == len(schedules) - 1) and call in (0, 1, 2, 7, 8):
                    write_cache(fixture, tag, wrapper.stream_cache)
            fixture.add_uint32(f"case.{index}.calls", len(schedule))
        fixture.add_uint32("fixture.cases", len(schedules))
        fixture.write_header_to_file()
        fixture.write_kv_data_to_file()
        fixture.write_tensors_to_file()
        fixture.close()
    manifest = {"reference": str(args.reference), "device": args.device, "seed": 314159, "steps": 10,
                "dtype": "float32", "prompt_frames": 40, "schedules": schedules,
                "vocoder_precision": "float32" if args.fp32_vocoder else "float64" if args.vocoder else None}
    (args.output / "flow-fixture.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0", help="torch device, e.g. cuda:0 or cpu")
    parser.add_argument("--vocoder", action="store_true")
    parser.add_argument("--fp32-vocoder", action="store_true", help="Use the all-F32 vocoder comparison path")
    args = parser.parse_args()
    if args.fp32_vocoder and not args.vocoder:
        parser.error("--fp32-vocoder requires --vocoder")
    export(args)
