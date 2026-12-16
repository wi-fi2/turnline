"""Voice activity detection: Silero VAD (ONNX) plus a small speech/silence state machine.

The state machine is separate from the model so it can be tested with scripted probabilities and
reused with any frame-level speech detector.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SR = 16_000
FRAME = 512  # samples per Silero frame at 16 kHz = 32 ms
FRAME_MS = FRAME * 1000 / SR

SILERO_URL = "https://github.com/snakers4/silero-vad/raw/v5.1.2/src/silero_vad/data/silero_vad.onnx"
SILERO_SHA256 = "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f"


_SESSIONS: dict[str, object] = {}


def _session(path: str | None):
    """One ONNX session per model file, shared by every stream; the recurrent state is per stream."""
    import onnxruntime as ort

    from .paths import fetch

    model = path or str(fetch(SILERO_URL, "silero_vad.onnx", SILERO_SHA256))
    if model not in _SESSIONS:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        _SESSIONS[model] = ort.InferenceSession(model, sess_options=opts, providers=["CPUExecutionProvider"])
    return _SESSIONS[model]


class SileroVAD:
    """Streaming Silero VAD v5. Feed 512-sample float32 frames; get a speech probability per frame."""

    def __init__(self, path: str | None = None):
        self._sess = _session(path)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(64, dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        if frame.shape != (FRAME,):
            raise ValueError(f"expected {FRAME} samples, got {frame.shape}")
        x = np.concatenate([self._context, frame.astype(np.float32)])[None, :]
        out, self._state = self._sess.run(None, {"input": x, "state": self._state, "sr": np.array(SR, dtype=np.int64)})
        self._context = x[0, -64:]
        return float(out[0, 0])

    def probs(self, audio: np.ndarray) -> np.ndarray:
        """Probabilities for every whole frame of a clip, from a fresh state."""
        self.reset()
        n = len(audio) // FRAME
        return np.array([self(audio[i * FRAME : (i + 1) * FRAME]) for i in range(n)], dtype=np.float32)


@dataclass(frozen=True)
class VADEvent:
    kind: str  # "speech_start" | "speech_end"
    frame: int  # index of the frame that triggered the event
    speech_frame: int  # first speech frame (start) or last speech frame (end)

    @property
    def ms(self) -> float:
        return (self.frame + 1) * FRAME_MS


class VADStateMachine:
    """Hysteresis on per-frame probabilities.

    speech_start fires after `start_frames` consecutive frames above `on`; speech_end fires once the
    probability has stayed below `off` for `hangover_ms`. The end event reports the last speech
    frame, so "end of speech" is known exactly even though the event fires `hangover_ms` later.
    """

    def __init__(self, on: float = 0.5, off: float = 0.35, start_frames: int = 3, hangover_ms: float = 200.0):
        if off > on:
            raise ValueError("off threshold must not exceed on threshold")
        self.on, self.off, self.start_frames = on, off, start_frames
        self.hangover_frames = max(1, math.ceil(hangover_ms / FRAME_MS - 1e-9))
        self.reset()

    def reset(self) -> None:
        self.frame = -1
        self.in_speech = False
        self._run = 0
        self._silence = 0
        self.last_speech_frame = -1

    @property
    def silence_ms(self) -> float:
        """Silence since the last speech frame (0 while speaking)."""
        return self._silence * FRAME_MS

    def push(self, prob: float) -> VADEvent | None:
        self.frame += 1
        if not self.in_speech:
            self._run = self._run + 1 if prob >= self.on else 0
            if self._run >= self.start_frames:
                self.in_speech, self._silence = True, 0
                self.last_speech_frame = self.frame
                return VADEvent("speech_start", self.frame, self.frame - self.start_frames + 1)
            return None
        if prob >= self.off:
            self._silence = 0
            self.last_speech_frame = self.frame
            return None
        self._silence += 1
        if self._silence >= self.hangover_frames:
            self.in_speech, self._run = False, 0
            return VADEvent("speech_end", self.frame, self.last_speech_frame)
        return None


def speech_regions(probs: np.ndarray, on: float = 0.5, off: float = 0.35, min_gap_frames: int = 1) -> list[tuple[int, int]]:
    """Offline [start, end) frame regions of speech, merging gaps shorter than `min_gap_frames`."""
    regions: list[list[int]] = []
    speaking = False
    for i, p in enumerate(probs):
        if not speaking and p >= on:
            speaking = True
            regions.append([i, i + 1])
        elif speaking and p >= off:
            regions[-1][1] = i + 1
        elif speaking:
            speaking = False
    merged: list[list[int]] = []
    for r in regions:
        if merged and r[0] - merged[-1][1] < min_gap_frames:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [(a, b) for a, b in merged]
