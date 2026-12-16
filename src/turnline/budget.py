"""Per-turn latency budgets with OpenTelemetry-style spans written to JSONL.

Every turn has one origin: the end of the user's speech (the end of the last audio frame the VAD
called speech). Stages are spans relative to that origin, so a waterfall can be drawn directly:

    endpoint  end of speech -> turn declared over
    asr       -> transcript ready
    llm       -> first token (the span continues to the last token)
    tts       -> first audio chunk ready to send
"""

from __future__ import annotations

import json
import os
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Default budget in ms from end of speech. A stage is "over" when its milestone lands after its mark.
DEFAULT_BUDGET = {"endpoint": 500.0, "asr": 900.0, "llm_first_token": 1400.0, "tts_first_audio": 1800.0}
MILESTONES = ("endpoint", "asr", "llm_first_token", "tts_first_audio")


@dataclass
class Span:
    name: str
    start_ms: float
    end_ms: float | None = None
    attrs: dict = field(default_factory=dict)
    span_id: str = field(default_factory=lambda: secrets.token_hex(8))


class TurnTrace:
    """Collects spans for one turn. Times are ms relative to `origin` (a `clock()` reading in seconds)."""

    def __init__(self, turn_id: int, origin: float, clock: Callable[[], float] = time.perf_counter, budget: dict | None = None):
        self.turn_id = turn_id
        self.origin = origin
        self.clock = clock
        self.budget = dict(budget or DEFAULT_BUDGET)
        self.trace_id = secrets.token_hex(16)
        self.spans: list[Span] = []
        self.marks: dict[str, float] = {}
        self.attrs: dict = {}

    def now_ms(self) -> float:
        return (self.clock() - self.origin) * 1000.0

    def start(self, name: str, at_ms: float | None = None, **attrs) -> Span:
        s = Span(name, self.now_ms() if at_ms is None else at_ms, attrs=attrs)
        self.spans.append(s)
        return s

    def end(self, span: Span, at_ms: float | None = None, **attrs) -> Span:
        span.end_ms = self.now_ms() if at_ms is None else at_ms
        span.attrs.update(attrs)
        return span

    def mark(self, milestone: str, at_ms: float | None = None) -> float:
        """Record the first time a milestone is reached; later calls keep the first value."""
        if milestone not in self.marks:
            self.marks[milestone] = self.now_ms() if at_ms is None else at_ms
        return self.marks[milestone]

    def over_budget(self) -> list[str]:
        return [m for m in MILESTONES if m in self.marks and m in self.budget and self.marks[m] > self.budget[m]]

    def summary(self) -> dict:
        return {
            "turn": self.turn_id,
            "trace_id": self.trace_id,
            "marks_ms": {k: round(v, 1) for k, v in self.marks.items()},
            "over_budget": self.over_budget(),
            "budget": self.budget,
            **self.attrs,
        }

    def otel(self) -> list[dict]:
        """Spans in an OpenTelemetry-like shape. Times are ms from end of speech, not unix nanos,
        because the origin is what the waterfall and the budget are defined against."""
        return [
            {
                "trace_id": self.trace_id,
                "span_id": s.span_id,
                "name": s.name,
                "turn": self.turn_id,
                "start_ms": round(s.start_ms, 2),
                "end_ms": None if s.end_ms is None else round(s.end_ms, 2),
                "attributes": s.attrs,
            }
            for s in self.spans
        ]


TEXT_ATTRS = ("transcript", "spoken")  # what the user said and what the agent answered


class TraceLog:
    """Appends one JSON object per finished turn: the summary plus its spans. What was said is left
    out unless `keep_text`: timings are enough for the benchmarks, and a public demo should not
    keep visitors' words."""

    def __init__(self, path: str | os.PathLike | None, keep_text: bool = False):
        self.path = Path(path) if path else None
        self.keep_text = keep_text
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, trace: TurnTrace, **extra) -> None:
        summary = trace.summary()
        if not self.keep_text:
            summary = {k: v for k, v in summary.items() if k not in TEXT_ATTRS}
        self.write_raw({"type": "turn", **summary, **extra, "spans": trace.otel()})

    def write_raw(self, record: dict) -> None:
        if self.path:
            with self.path.open("a") as f:
                f.write(json.dumps(record) + "\n")


def read(path: str | os.PathLike, kind: str = "turn") -> list[dict]:
    rows = [json.loads(line) for line in Path(path).open() if line.strip()]
    return [r for r in rows if r.get("type", "turn") == kind]


def percentiles(turns: list[dict], keys=MILESTONES) -> dict:
    """p50/p95 (ms from end of speech) for each milestone, over the turns that reached it."""
    out = {}
    for k in keys:
        v = np.array([t["marks_ms"][k] for t in turns if k in t.get("marks_ms", {})], dtype=float)
        if len(v):
            out[k] = {"n": int(len(v)), "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))}
    return out


def stage_durations(turns: list[dict]) -> dict:
    """p50/p95 of each stage's own duration (milestone minus the previous milestone)."""
    out = {}
    for prev, cur in zip(MILESTONES, MILESTONES[1:]):
        v = np.array([t["marks_ms"][cur] - t["marks_ms"][prev] for t in turns if cur in t["marks_ms"] and prev in t["marks_ms"]])
        if len(v):
            out[f"{prev}->{cur}"] = {"n": int(len(v)), "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))}
    return out
