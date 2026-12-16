"""Small PCM helpers shared by the server, the replay harness and the benchmarks."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np

SR = 16_000


def load(path_or_bytes: str | Path | bytes, sr: int = SR) -> np.ndarray:
    """Mono float32 at `sr`."""
    import soundfile as sf

    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes) else str(path_or_bytes)
    audio, file_sr = sf.read(src, dtype="float32", always_2d=True)
    return resample(audio.mean(axis=1), file_sr, sr)


def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    """Linear-interpolation resampler. Adequate for speech going into ASR/VAD; not for music."""
    if src == dst or len(x) == 0:
        return x.astype(np.float32)
    n = int(round(len(x) * dst / src))
    t = np.arange(n) * (src / dst)
    return np.interp(t, np.arange(len(x)), x).astype(np.float32)


def to_pcm16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1.0, 1.0) * 32767).astype("<i2").tobytes()


def from_pcm16(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype="<i2").astype(np.float32) / 32768.0
