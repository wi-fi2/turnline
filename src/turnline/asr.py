"""Speech recognition: local faster-whisper by default, Groq's hosted Whisper when a key is set."""

from __future__ import annotations

import io
import os
import time
from dataclasses import dataclass

import numpy as np

from .audio import SR, to_pcm16


@dataclass
class Transcript:
    text: str
    logprob: float  # mean token log-probability reported by Whisper (0 when unavailable)
    seconds: float  # wall-clock time of the call


class LocalWhisper:
    def __init__(self, model: str = "base", threads: int = 3, compute_type: str = "int8"):
        from faster_whisper import WhisperModel

        from .paths import whisper_dir

        self.name = f"faster-whisper/{model}/{compute_type}"
        self._model = WhisperModel(
            str(whisper_dir(model)), device="cpu", compute_type=compute_type, cpu_threads=threads, num_workers=1
        )

    def __call__(self, audio: np.ndarray, language: str = "en") -> Transcript:
        t0 = time.perf_counter()
        segments, _ = self._model.transcribe(
            audio.astype(np.float32),
            language=language,
            beam_size=1,
            condition_on_previous_text=False,
            vad_filter=False,
            without_timestamps=True,
        )
        segs = list(segments)
        text = " ".join(s.text.strip() for s in segs).strip()
        lp = float(np.mean([s.avg_logprob for s in segs])) if segs else 0.0
        return Transcript(text, lp, time.perf_counter() - t0)


class GroqWhisper:
    """Hosted Whisper. The key is read from the environment at call time and never stored."""

    def __init__(self, model: str = "whisper-large-v3-turbo"):
        self.name = f"groq/{model}"
        self.model = model

    def __call__(self, audio: np.ndarray, language: str = "en") -> Transcript:
        import httpx
        import soundfile as sf

        buf = io.BytesIO()
        sf.write(buf, np.frombuffer(to_pcm16(audio), dtype="<i2"), SR, format="WAV", subtype="PCM_16")
        t0 = time.perf_counter()
        r = httpx.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
            files={"file": ("turn.wav", buf.getvalue(), "audio/wav")},
            data={"model": self.model, "language": language, "response_format": "json"},
            timeout=30,
        )
        r.raise_for_status()
        return Transcript(r.json()["text"].strip(), 0.0, time.perf_counter() - t0)


LANG_CODES = {"eng": "en", "hin": "hi"}
