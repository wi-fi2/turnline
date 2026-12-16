"""Text to speech on the CPU with Piper (MIT).

Two voices from rhasspy/piper-voices, pinned by revision and checksum:

* ``ljspeech`` (default): trained on LJ Speech, which is public domain. This is what `serve` and
  the Docker image use.
* ``lessac``: trained on the Blizzard 2013 Lessac data, whose licence is a research-only agreement
  that rules out redistribution and commercial use. The committed live benchmarks (replay,
  barge-in) were measured with it, so the benches still default to it; it is downloaded on use and
  never baked into the image.
"""

from __future__ import annotations

import numpy as np

VOICE_REV = "58a8b9408e89ae616f72cdef2df05ebce43aa58d"
VOICES = {
    "ljspeech": ("en/en_US/ljspeech/medium/en_US-ljspeech-medium", "6f52a751e2349abe7a76735eb09dc1875298c77ea2342ffd2fef79ff81b87f22"),
    "lessac": ("en/en_US/lessac/medium/en_US-lessac-medium", "5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f"),
}
DEFAULT_VOICE = "ljspeech"


class PiperTTS:
    def __init__(self, threads: int = 2, voice: str = DEFAULT_VOICE):
        import onnxruntime as ort
        from piper_tts import PiperVoice

        from .paths import fetch

        path, sha256 = VOICES[voice]
        stem = path.rsplit("/", 1)[1]
        base = f"https://huggingface.co/rhasspy/piper-voices/resolve/{VOICE_REV}/{path}"
        model = fetch(base + ".onnx", f"piper/{stem}.onnx", sha256)
        fetch(base + ".onnx.json", f"piper/{stem}.onnx.json")
        self.voice = PiperVoice.load(model)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.voice.session = ort.InferenceSession(str(model), sess_options=opts, providers=["CPUExecutionProvider"])
        self.sample_rate = self.voice.config.sample_rate
        self.name = f"piper/{stem}"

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
