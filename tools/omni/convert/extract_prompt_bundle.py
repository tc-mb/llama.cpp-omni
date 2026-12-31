#!/usr/bin/env python3
"""Extract a Token2Wav prompt bundle from a reference WAV for custom C++ TTS voices.

Produces the three binary files expected by `Token2WavSession::init_from_prompt_bundle()`:
  - `spk_f32.bin`             : [192] raw unnormalized FP32 CAM++ speaker embedding
  - `prompt_tokens_i32.bin`   : [T_raw + 3] 25 Hz INT32 CosyVoice2 / StepAudio2 speech tokens
                                (with `tokens[:3]` appended as lookahead, matching `Token2wav.set_stream_cache()`)
  - `prompt_mel_btc_f32.bin`  : [T_raw * 2, 80] 24 kHz FP32 log-mel spectrogram
                                (aligned to `(T_tok - 3) * 2`, replicate-padded if needed)

Unlike `convert_o5_t2w.py`, this script does NOT require the full PyTorch Token2Wav
weights or the `stepaudio2` reference repo — only `campplus.onnx` and
`speech_tokenizer_v2_25hz.onnx` (from `FunAudioLLM/CosyVoice2-0.5B`).

After generating the bundle, run `token2wav-example` with `OMNI_T2W_PROMPT_BUNDLE_DIR`,
`T2W_EXPORT_CACHE_DIR`, and `OMNI_T2W_EXPORT_ONLY=1` to bake a step-matched
`prompt_cache.gguf` for `llama-omni-cli` / `llama-omni-server`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torchaudio


def compute_mel_24k_80(wav_24k: torch.Tensor) -> np.ndarray:
    """Compute 24 kHz 80-bin Slaney log-mel matching CosyVoice / Matcha-TTS."""
    n_fft = 1920
    hop_size = 480
    win_size = 1920
    sr = 24000
    pad = (n_fft - hop_size) // 2
    y = torch.nn.functional.pad(wav_24k.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    window = torch.hann_window(win_size, dtype=y.dtype, device=y.device)
    spec = torch.stft(
        y,
        n_fft=n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=window,
        center=False,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-9)
    fb = torchaudio.functional.melscale_fbanks(
        n_freqs=n_fft // 2 + 1,
        f_min=0.0,
        f_max=8000.0,
        n_mels=80,
        sample_rate=sr,
        norm="slaney",
        mel_scale="slaney",
    ).T  # [80, n_freqs]
    mel = torch.matmul(fb, mag)
    log_mel = torch.log(torch.clamp(mel, min=1e-5))
    return log_mel.squeeze(0).transpose(0, 1).contiguous().numpy().astype(np.float32)


def compute_whisper_log_mel_128(wav_16k: torch.Tensor) -> np.ndarray:
    """Compute 16 kHz 128-bin Whisper log-mel (padding=0) for `speech_tokenizer_v2_25hz.onnx`."""
    n_fft = 400
    hop_length = 160
    window = torch.hann_window(n_fft, dtype=wav_16k.dtype)
    stft = torch.stft(wav_16k, n_fft, hop_length, window=window, return_complex=True)
    magnitudes = stft[..., :-1].abs() ** 2
    fb = torchaudio.functional.melscale_fbanks(
        n_freqs=n_fft // 2 + 1,
        f_min=0.0,
        f_max=8000.0,
        n_mels=128,
        sample_rate=16000,
        norm="slaney",
        mel_scale="slaney",
    ).T
    mel_spec = fb @ magnitudes
    log_spec = torch.clamp(mel_spec, min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec.numpy().astype(np.float32)


def extract_bundle(
    wav_path: Path,
    campplus_onnx: Path,
    speech_tokenizer_v2_onnx: Path,
    output_dir: Path,
    max_duration_s: float = 10.0,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    wav, sr = torchaudio.load(str(wav_path))
    wav = wav.mean(dim=0, keepdim=True).float()
    if max_duration_s > 0:
        max_samples = int(sr * max_duration_s)
        if wav.shape[1] > max_samples:
            wav = wav[:, :max_samples]

    wav_16k = torchaudio.functional.resample(wav, sr, 16000) if sr != 16000 else wav
    wav_24k = torchaudio.functional.resample(wav, sr, 24000) if sr != 24000 else wav

    # 1. Raw unnormalized 192-d CAM++ speaker embedding
    camp_sess = ort.InferenceSession(str(campplus_onnx), providers=["CPUExecutionProvider"])
    fbank = torchaudio.compliance.kaldi.fbank(wav_16k, num_mel_bins=80, dither=0, sample_frequency=16000)
    fbank = fbank - fbank.mean(dim=0, keepdim=True)
    spk = camp_sess.run(None, {camp_sess.get_inputs()[0].name: fbank.unsqueeze(0).numpy()})[0]
    spk = np.ascontiguousarray(spk.reshape(-1), dtype=np.float32)
    if spk.shape != (192,):
        raise RuntimeError(f"Expected 192-d speaker embedding from campplus, got {spk.shape}")

    # 2. 25 Hz speech tokens via speech_tokenizer_v2_25hz.onnx (6561 vocab)
    tok_sess = ort.InferenceSession(str(speech_tokenizer_v2_onnx), providers=["CPUExecutionProvider"])
    mel_128 = compute_whisper_log_mel_128(wav_16k)
    in0, in1 = tok_sess.get_inputs()[0].name, tok_sess.get_inputs()[1].name
    tokens = tok_sess.run(
        None,
        {
            in0: mel_128,
            in1: np.array([mel_128.shape[2]], dtype=np.int32),
        },
    )[0]
    tokens = np.ascontiguousarray(tokens.reshape(-1), dtype=np.int32)
    if len(tokens) < 3:
        raise RuntimeError(f"Reference audio is too short (T_raw={len(tokens)}); provide at least 3-6 seconds of speech.")

    # 3. Align tokens & 24 kHz 80-bin mel to match Token2wav.set_stream_cache() and default_ref_audio:
    #    - Append first 3 tokens as lookahead -> T_tok = T_raw + 3 (kPreLookahead=3)
    #    - Replicate-pad (or crop) mel to T_mel = T_raw * 2 == (T_tok - 3) * 2 (up_rate=2)
    mel_80 = compute_mel_24k_80(wav_24k)
    if mel_80.shape[0] == 0:
        raise RuntimeError("Extracted empty mel spectrogram from reference audio.")
    tokens_aligned = np.ascontiguousarray(np.concatenate([tokens, tokens[:3]]), dtype=np.int32)
    t_mel_expect = (len(tokens_aligned) - 3) * 2
    if mel_80.shape[0] < t_mel_expect:
        pad = np.repeat(mel_80[-1:, :], t_mel_expect - mel_80.shape[0], axis=0)
        mel_aligned = np.ascontiguousarray(np.concatenate([mel_80, pad], axis=0), dtype=np.float32)
    else:
        mel_aligned = np.ascontiguousarray(mel_80[:t_mel_expect], dtype=np.float32)

    spk.tofile(output_dir / "spk_f32.bin")
    tokens_aligned.tofile(output_dir / "prompt_tokens_i32.bin")
    mel_aligned.tofile(output_dir / "prompt_mel_btc_f32.bin")

    print(f"Exported prompt bundle to: {output_dir}")
    print(f"  spk_f32.bin            : shape={spk.shape}, norm={float(np.linalg.norm(spk)):.4f}")
    print(
        f"  prompt_tokens_i32.bin  : T_tok={len(tokens_aligned)} (T_raw={len(tokens)} + 3 lookahead), "
        f"range=[{int(tokens_aligned.min())}, {int(tokens_aligned.max())}]"
    )
    print(f"  prompt_mel_btc_f32.bin : shape={mel_aligned.shape} (aligned to 2*(T_tok-3)={t_mel_expect})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wav", type=Path, required=True, help="Path to 3-10s clean reference speech WAV")
    parser.add_argument("--campplus", type=Path, required=True, help="Path to campplus.onnx")
    parser.add_argument("--speech-tokenizer-v2", type=Path, required=True, help="Path to speech_tokenizer_v2_25hz.onnx")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for prompt bundle .bin files")
    parser.add_argument("--max-duration", type=float, default=10.0, help="Truncate reference WAV to at most N seconds (default: 10.0)")
    args = parser.parse_args()
    extract_bundle(
        wav_path=args.wav,
        campplus_onnx=args.campplus,
        speech_tokenizer_v2_onnx=args.speech_tokenizer_v2,
        output_dir=args.output_dir,
        max_duration_s=args.max_duration,
    )


if __name__ == "__main__":
    main()
