"""Text to speech on the CPU with Piper (MIT; voice en_US-lessac-medium)."""

from __future__ import annotations

import numpy as np

VOICE_REV = "58a8b9408e89ae616f72cdef2df05ebce43aa58d"
VOICE = "en/en_US/lessac/medium/en_US-lessac-medium"
VOICE_SHA256 = "5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f"


class PiperTTS:
    def __init__(self, threads: int = 2):
        import onnxruntime as ort
        from piper_tts import PiperVoice

        from .paths import fetch

        base = f"https://huggingface.co/rhasspy/piper-voices/resolve/{VOICE_REV}/{VOICE}"
        model = fetch(base + ".onnx", "piper/en_US-lessac-medium.onnx", VOICE_SHA256)
        fetch(base + ".onnx.json", "piper/en_US-lessac-medium.onnx.json")
        self.voice = PiperVoice.load(model)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.voice.session = ort.InferenceSession(str(model), sess_options=opts, providers=["CPUExecutionProvider"])
        self.sample_rate = self.voice.config.sample_rate
        self.name = "piper/en_US-lessac-medium"

    def __call__(self, text: str) -> bytes:
        """16-bit mono PCM at `sample_rate` for one chunk of text."""
        return b"".join(c.audio_int16_bytes for c in self.voice.synthesize(text))


class ToneTTS:
    """Stand-in for tests and CI: a short tone per word, no model download."""

    sample_rate = 16_000
    name = "tone"

    def __call__(self, text: str) -> bytes:
        n = max(1, len(text.split())) * 1600
        t = np.arange(n) / self.sample_rate
        return (0.1 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2").tobytes()
