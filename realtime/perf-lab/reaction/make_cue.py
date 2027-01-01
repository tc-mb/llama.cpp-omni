"""Recreate green.wav with the existing local Kokoro benchmark assets on CPU."""
import hashlib
import sys
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

import os
WORK = Path(os.environ.get("OMNI_CUA_WORK",str(Path.home()/"minicpm-cua/work")))
CUE = "Wait until the screen turns green. Then click the button once."
OUTPUT = Path(__file__).with_name("green.wav")


def main():
    sys.path[:0] = [str(WORK / "ort"), str(WORK / "benchlib")]
    import onnxruntime as ort
    from kokoro_onnx import Kokoro

    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(WORK / "cua/kokoro-v1.0.int8.onnx"),
                                   sess_options=options, providers=["CPUExecutionProvider"])
    voice = Kokoro.from_session(session, str(WORK / "cua/voices-v1.0.bin"))
    data, rate = voice.create(CUE, voice="af_heart", speed=1.0, lang="en-us")
    audio = resample_poly(data, 16000, rate)
    if not np.isfinite(audio).all() or not 0.01 < np.max(np.abs(audio)) < 1:
        raise ValueError("Invalid or clipping signal")
    pcm = (audio * 32767).astype("<i2")
    with wave.open(str(OUTPUT), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(pcm.tobytes())
    with wave.open(str(OUTPUT), "rb") as f:
        assert (f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, 16000)
        signal = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2") / 32768
        assert len(signal) == len(audio)
    print(session.get_providers(), len(signal), len(signal) / 16000, "seconds")
    print("peak dBFS", 20 * np.log10(np.max(np.abs(signal))), "rms dBFS", 10 * np.log10(np.mean(signal**2)))
    print("SHA256", hashlib.sha256(OUTPUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
