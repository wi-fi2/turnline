"""Endpointing policies and the latency / false-interruption trade-off they make.

A policy decides, at each pause, how long to wait before declaring the turn over. Two numbers grade it:

* **false-interruption rate (FIR)**: over mid-turn pauses that last long enough for the VAD to end
  speech (>= 200 ms), the share in which the agent declares the turn over before the speaker
  resumes. A pause of duration d is cut off by a decision taken at time t when d > t. t is the
  policy's nominal time (its timer), with model compute counted as instant: a model that wrongly
  says "done" is charged with a cut-off even if it was too slow to act before the speaker resumed.
* **latency**: over finished turns, the time from the last speech frame until the transcript is
  ready for the LLM (decision delay plus any ASR still to run).

Pause durations come from an empirical pool (see the benchmark), and FIR is computed as an exact
expectation over that pool rather than by pairing each clip with one random draw.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..vad import FRAME_MS


def quantise(ms: float) -> float:
    """A silence timer driven by 32 ms VAD frames fires at the first frame boundary at or after `ms`."""
    return float(np.ceil(ms / FRAME_MS) * FRAME_MS)


class PausePool:
    def __init__(self, pauses_ms):
        self.p = np.sort(np.asarray(pauses_ms, dtype=float))
        if len(self.p) == 0:
            raise ValueError("empty pause pool")

    def survival(self, t_ms):
        """P(pause > t): the chance a mid-turn pause is still going at time t (vectorised)."""
        t = np.asarray(t_ms, dtype=float)
        return 1.0 - np.searchsorted(self.p, t, side="right") / len(self.p)


@dataclass(frozen=True)
class Fixed:
    """Wait a fixed silence time, then run ASR."""

    silence_ms: float

    @property
    def name(self) -> str:
        return f"fixed-{int(self.silence_ms)}ms"

    def decide(self, n: int, asr_ms: np.ndarray, **_) -> tuple[np.ndarray, np.ndarray]:
        t = np.full(n, quantise(self.silence_ms))
        return t, t + asr_ms  # (nominal decision time, time the transcript is ready)


@dataclass(frozen=True)
class Scored:
    """Score the turn at the first check (200 ms of silence) and wait according to the score.

    A score >= `hi` ends the turn as soon as the score is known; `lo` <= score < `hi` waits until
    `mid_ms`; anything lower waits until `fallback_ms`. With hi == lo this is the usual one-shot
    "model says done, else fall back to a long timeout" policy.

    `needs_asr` is true for a model that reads the transcript: ASR then runs before the decision and
    its time is on the critical path for every turn; the transcript is reused once the turn ends.
    For an audio-only model ASR starts only once the turn is declared over.
    """

    label: str
    hi: float
    lo: float
    mid_ms: float
    fallback_ms: float
    needs_asr: bool
    check_ms: float = 200.0

    @property
    def name(self) -> str:
        return f"{self.label}(hi={self.hi:.2f},lo={self.lo:.2f},mid={int(self.mid_ms)},fb={int(self.fallback_ms)})"

    def decide(self, n: int, asr_ms: np.ndarray, score: np.ndarray, model_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        check = quantise(self.check_ms)
        nominal = np.where(score >= self.hi, check, np.where(score >= self.lo, quantise(self.mid_ms), quantise(self.fallback_ms)))
        known = check + model_ms + (asr_ms if self.needs_asr else 0.0)
        decided = np.maximum(nominal, known)  # a verdict cannot be acted on before the model has given it
        ready = decided if self.needs_asr else decided + asr_ms
        return nominal, ready


def evaluate(policy, complete: dict, incomplete: dict, pool: PausePool) -> dict:
    """`complete` / `incomplete` hold per-clip arrays: asr_ms, score, model_ms."""
    _, ready = policy.decide(len(complete["asr_ms"]), **complete)
    decided_inc, _ = policy.decide(len(incomplete["asr_ms"]), **incomplete)
    return {"latency": ready, "fir_per_clip": pool.survival(decided_inc)}


def summarise(latency: np.ndarray, fir_per_clip: np.ndarray) -> dict:
    return {
        "fir": float(np.mean(fir_per_clip)),
        "p50_ms": float(np.percentile(latency, 50)),
        "p95_ms": float(np.percentile(latency, 95)),
        "mean_ms": float(np.mean(latency)),
    }
