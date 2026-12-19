#!/usr/bin/env python3
"""Freeze the delivered O5 reference and separately labelled FP32 comparison fixtures."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "gguf-py"))
sys.path.insert(0, str(REPO / "tools/omni/convert"))
import gguf
from convert_causal_hift import config_values


def load_reference_vocoder(reference, device):
    source = reference / "extras/minicpmo-utils/src"
    sys.path.insert(0, str(source))
    from stepaudio2.causal_vocoder.generator import CausalHiFTGenerator
    from stepaudio2.causal_vocoder.f0_predictor import CausalConvRNNF0Predictor
    assets = reference / "hf/assets/token2wav_causal_vocoder"
    values = config_values(assets / "config.yaml")
    model = CausalHiFTGenerator(
        in_channels=80, base_channels=512, nb_harmonics=8, sampling_rate=24000,
        upsample_rates=values["upsample_rates"], upsample_kernel_sizes=values["upsample_kernel_sizes"],
        resblock_kernel_sizes=[3, 7, 11], resblock_dilation_sizes=[[1, 3, 5]] * 3,
        source_resblock_kernel_sizes=[7, 7, 11], source_resblock_dilation_sizes=[[1, 3, 5]] * 3,
        conv_pre_look_right=4, f0_predictor=CausalConvRNNF0Predictor()).eval()
    model.load_state_dict(torch.load(assets / "hift.pt", map_location="cpu", weights_only=True), strict=True)
    return model.to(device)


def make_bounded_vocoder(model, fp32=False):
    from stepaudio2.causal_vocoder.bounded_vocoder import BoundedVocoder
    if not fp32:
        return BoundedVocoder(model)

    class Float32BoundedVocoder(BoundedVocoder):
        def reset(self):
            super().reset()
            self.cache["phase"] = self.cache["phase"].float()

        def _source(self, f0, frame_offset):
            oscillator = self.model.m_source.l_sin_gen
            self._observe(cumsum_frames=f0.shape[-1])
            harmonics = torch.arange(1, self.model.nb_harmonics + 2, device=f0.device, dtype=f0.dtype)
            increments = (f0[:, :, None] * harmonics / self.model.sampling_rate).remainder(1)
            cycles = increments.cumsum(dim=1) * self.hop + self.cache["phase"]
            self.cache["phase"] = cycles[:, -1:].remainder(1).clone()
            sine = (cycles.remainder(1) * (2 * math.pi)).sin().repeat_interleave(self.hop, dim=1)
            voiced = (f0[:, :, None] > oscillator.voiced_threshold).to(f0).repeat_interleave(self.hop, dim=1)
            amplitude = voiced * oscillator.noise_std + (1 - voiced) * oscillator.sine_amp / 3
            table = oscillator.sine_waves
            positions = torch.arange(frame_offset * self.hop, frame_offset * self.hop + sine.shape[1],
                                     device=table.device).remainder(table.shape[1])
            excitation = sine * oscillator.sine_amp * voiced + amplitude * table[:, positions].to(f0)
            return self.model.m_source.l_tanh(self.model.m_source.l_linear(excitation)).transpose(1, 2)

    bounded = Float32BoundedVocoder(model)
    model.f0_predictor.float()
    original_forward = model.f0_predictor.forward

    def forward(features, *args, **kwargs):
        return original_forward(features.float(), *args, **kwargs)

    model.f0_predictor.forward = forward
    return bounded


def export(args):
    torch.set_num_threads(8)
    torch.manual_seed(1234)
    torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
    torch.backends.cudnn.allow_tf32 = args.allow_tf32
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    assets = args.reference / "hf/assets/token2wav_causal_vocoder"
    model = load_reference_vocoder(args.reference, args.device)
    bounded = make_bounded_vocoder(model, args.fp32)
    noise = torch.rand(1, 640 * 480, 9, device=args.device)
    model.m_source.l_sin_gen.sine_waves = noise
    writer = gguf.GGUFWriter(args.output, "o5_t2w_fixture")
    writer.add_uint32("fixture.revision", 2 if args.fp32 else 1)
    writer.add_string("fixture.f0_phase_precision", "float32" if args.fp32 else "float64")
    writer.add_bool("fixture.allow_tf32", args.allow_tf32)
    writer.add_tensor("noise", noise.squeeze(0).cpu().numpy())
    cases = [[1], [2], [3], [4], [7], [8], [9], [15], [16], [17], [50], [56],
             [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 50, 56], [50] * 8]
    mel = torch.randn(1, 80, 640, device=args.device) * 1.5 - 4.0
    with torch.inference_mode():
        for frames in (1, 4, 9, 16, 27):
            for final in (False, True):
                if not final and frames <= 3:
                    continue
                features = mel[:, :, :frames]
                f0 = model.f0_predictor(features.double(), finalize=final).float()
                tag = f"f0.{frames}.{int(final)}"
                writer.add_tensor(tag + ".mel", features.squeeze(0).cpu().numpy())
                writer.add_tensor(tag + ".out", f0.squeeze(0).cpu().numpy())
        f0 = model.f0_predictor(mel[:, :, :16].double(), finalize=True).float()
        bounded.reset()
        source_pcm = bounded._source(f0, 0)
        writer.add_tensor("source.f0", f0.squeeze(0).cpu().numpy())
        writer.add_tensor("source.out", source_pcm.flatten().cpu().numpy())
        writer.add_tensor("source.phase", bounded.cache["phase"].flatten().cpu().numpy())
        real, imag = model._stft(source_pcm.squeeze(1))
        writer.add_tensor("source.stft_real", real.squeeze(0).cpu().numpy())
        writer.add_tensor("source.stft_imag", imag.squeeze(0).cpu().numpy())
        for index, schedule in enumerate(cases):
            bounded.reset()
            pos = 0
            for call, frames in enumerate(schedule):
                features = mel[:, :, pos:pos + frames]
                pcm = bounded.stream(features, finalize=False)
                tag = f"case.{index}.{call}"
                writer.add_tensor(tag + ".mel", features.squeeze(0).cpu().numpy())
                if pcm.numel():
                    writer.add_tensor(tag + ".pcm", pcm.flatten().cpu().numpy())
                writer.add_tensor(tag + ".phase", bounded.cache["phase"].flatten().cpu().numpy())
                writer.add_array(tag + ".offsets", [int(bounded.cache[name].item()) for name in
                                                    ("mel_offset", "source_offset", "source_end", "speech_offset")])
                pos += frames
            tail = bounded.stream(mel[:, :, :0], finalize=True)
            if tail.numel():
                writer.add_tensor(f"case.{index}.tail", tail.flatten().cpu().numpy())
            bounded.reset()
            first_final = bounded.stream(mel[:, :, :pos], finalize=True)
            writer.add_tensor(f"case.{index}.only_final", first_final.flatten().cpu().numpy())
            writer.add_uint32(f"case.{index}.calls", len(schedule))
    writer.add_uint32("fixture.cases", len(cases))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    manifest = {"reference": str(args.reference), "device": args.device, "torch": torch.__version__,
                "seed": 1234, "block_frames": 16, "schedules": cases,
                "f0_phase_precision": "float32" if args.fp32 else "float64", "allow_tf32": args.allow_tf32}
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fp32", action="store_true", help="Export a separately labelled all-F32 comparison")
    parser.add_argument("--allow-tf32", action="store_true", help="Allow the Python CUDA backend's TF32 paths")
    export(parser.parse_args())
