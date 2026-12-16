"""Endpointing policies and the latency / false-interruption trade-off they make.

A policy decides, at each pause, how long to wait before declaring the turn over. Two numbers grade it:

* **false-interruption rate (FIR)**: over mid-turn pauses that last long enough for the VAD to end
  speech (>= 200 ms), the share in which the agent declares the turn over before the speaker
  resumes. A pause of duration d is cut off by a decision taken at time t when d > t. t is the
  policy's nominal time (its timer), with model compute counted as instant: a model that wrongly
  says "done" is charged with a cut-off even if it was too slow to act before the speaker resumed.
* **latency**, over finished turns, measured from the last speech frame in two ways:
  - *decision*: until the turn is declared over (the timer, plus model compute, plus for a model
    that reads the transcript the ASR it has to wait for). This is the delay the endpointer adds.
  - *ready*: until the turn is over and the transcript is in hand, so the LLM can start. Every
    policy starts ASR speculatively when the VAD reports end of speech (the first check, 224 ms),
    so a long timer overlaps with ASR. No policy gets credit for pipelining that another lacks.

Pause durations come from an empirical pool (see the benchmark), and FIR is computed as an exact
expectation over that pool rather than by pairing each clip with one random draw.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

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


CHECK_MS = quantise(200.0)  # the VAD reports end of speech after 7 silent frames: the first check


class Times(NamedTuple):
    nominal: np.ndarray  # the policy's own timer: what FIR is judged at
    decided: np.ndarray  # when the turn is declared over, compute included
    ready: np.ndarray  # when it is over and the transcript is in hand


def _ready(decided: np.ndarray, asr_ms: np.ndarray) -> np.ndarray:
    return np.maximum(decided, CHECK_MS + asr_ms)  # speculative ASR from the first check, for every policy


@dataclass(frozen=True)
class Fixed:
    """Wait a fixed silence time. ASR runs meanwhile, from the first check."""

    silence_ms: float

    @property
    def name(self) -> str:
        return f"fixed-{int(self.silence_ms)}ms"

    def decide(self, n: int, asr_ms: np.ndarray, **_) -> Times:
        t = np.full(n, quantise(self.silence_ms))
        return Times(t, t, _ready(t, asr_ms))


@dataclass(frozen=True)
class Scored:
    """Score the turn at the first check (200 ms of silence) and wait according to the score.

    A score >= `hi` ends the turn as soon as the score is known; `lo` <= score < `hi` waits until
    `mid_ms`; anything lower waits until `fallback_ms`. With hi == lo this is the usual one-shot
    "model says done, else fall back to a long timeout" policy.

    `needs_asr` is true for a model that reads the transcript: its verdict waits for ASR (started at
    the check, alongside the acoustic features), so ASR time is on its decision path for every turn.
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

    def decide(self, n: int, asr_ms: np.ndarray, score: np.ndarray, model_ms: np.ndarray) -> Times:
        check = quantise(self.check_ms)
        nominal = np.where(score >= self.hi, check, np.where(score >= self.lo, quantise(self.mid_ms), quantise(self.fallback_ms)))
        known = check + (np.maximum(model_ms, asr_ms) if self.needs_asr else model_ms)
        decided = np.maximum(nominal, known)  # a verdict cannot be acted on before the model has given it
        return Times(nominal, decided, _ready(decided, asr_ms))


def evaluate(policy, complete: dict, incomplete: dict, pool: PausePool) -> dict:
    """`complete` / `incomplete` hold per-clip arrays: asr_ms, score, model_ms."""
    done = policy.decide(len(complete["asr_ms"]), **complete)
    cut = policy.decide(len(incomplete["asr_ms"]), **incomplete)
    return {"latency": done.ready, "decision": done.decided, "nominal": done.nominal, "fir_per_clip": pool.survival(cut.nominal)}


def summarise(latency: np.ndarray, fir_per_clip: np.ndarray, decision: np.ndarray, nominal: np.ndarray | None = None) -> dict:
    """`p50_ms` / `p95_ms` are the ready latency; `decision_*` the endpointer's own delay; `nominal_*`
    the policy's timer on finished turns, as if every model call were instant."""
    out = {
        "fir": float(np.mean(fir_per_clip)),
        "p50_ms": float(np.percentile(latency, 50)),
        "p95_ms": float(np.percentile(latency, 95)),
        "mean_ms": float(np.mean(latency)),
        "decision_p50_ms": float(np.percentile(decision, 50)),
        "decision_p95_ms": float(np.percentile(decision, 95)),
    }
    out["decision_mean_ms"] = float(np.mean(decision))
    if nominal is not None:
        out |= {
            "nominal_p50_ms": float(np.percentile(nominal, 50)),
            "nominal_p95_ms": float(np.percentile(nominal, 95)),
            "nominal_mean_ms": float(np.mean(nominal)),
            # finished turns the policy ends at the first check (score >= hi): a bimodal policy's
            # median can flip between the two modes, so this and the mean describe it better
            "first_check_share": float(np.mean(nominal <= CHECK_MS)),
            # share of finished turns per timer value (a scored policy has at most three: check, mid, fallback)
            "nominal_shares": {str(int(v)): float(np.mean(nominal == v)) for v in np.unique(nominal)}
            if len(np.unique(nominal)) <= 3
            else None,
        }
    return out
