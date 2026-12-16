"""Deterministic replay: feed scripted audio through a Session without a microphone.

An episode is a list of steps. Audio is cut into 32 ms frames and fed either in real time (pace=1,
for latency numbers) or as fast as the session accepts it (pace=0, for tests). Barge-in is scripted in
frames after the agent's first audio, not in wall-clock time, so the same episode makes the same
decisions at any pace.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

import numpy as np

from .agent import Components, Session
from .audio import to_pcm16
from .budget import TraceLog
from .vad import FRAME, FRAME_MS


@dataclass
class Step:
    audio: np.ndarray  # 16 kHz float32
    silence_after_ms: float = 0.0
    barge_in_after_ms: float | None = None  # start this step this long after the agent's first audio
    label: str = ""


@dataclass
class Episode:
    id: str
    steps: list[Step]
    expected_turns: int | None = None  # turns the speaker means to take; more turn_end events = premature cut-offs
    tail_ms: float = 4000.0  # silence fed after the script so the last response can finish


class Recorder:
    """A transport that keeps everything the session sends, in order (`seq`) and with times."""

    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.seq = 0
        self.messages: list[tuple[int, dict]] = []
        self.audio: list[tuple[int, int, int]] = []  # (seq, turn, n_bytes)
        self.audio_start_at: dict[int, float] = {}  # turn -> clock time its first audio was sent

    async def send_json(self, data: dict) -> None:
        self.seq += 1
        self.messages.append((self.seq, data))
        if data["type"] == "audio_start":
            self.audio_start_at[data["turn"]] = self.clock()

    async def send_bytes(self, data: bytes) -> None:
        self.seq += 1
        self.audio.append((self.seq, int.from_bytes(data[:4], "little"), len(data) - 4))


def _frames(x: np.ndarray):
    n = int(np.ceil(len(x) / FRAME))
    x = np.pad(x.astype(np.float32), (0, n * FRAME - len(x)))
    for i in range(n):
        yield x[i * FRAME : (i + 1) * FRAME]


def _silence(ms: float, noise: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
    n = int(round(ms / FRAME_MS)) * FRAME
    if noise and rng is not None:
        return (rng.standard_normal(n) * noise).astype(np.float32)
    return np.zeros(n, dtype=np.float32)


class VirtualClock:
    """Audio time: frame i arrives at (i + 1) * 32 ms, and model calls take no time."""

    def __init__(self):
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


async def run_episode(ep: Episode, c: Components, pace: float = 1.0, log: TraceLog | None = None, settle_s: float = 30.0) -> dict:
    """pace=1 replays in real time on the wall clock (latency numbers); pace=0 replays as fast as
    possible on a virtual clock, where marks are pure policy delays (tests, determinism)."""
    vclock = VirtualClock() if pace == 0 else None
    clock = vclock or time.perf_counter
    rec = Recorder(clock)
    s = Session(c, rec, log, clock=clock)
    t0 = time.perf_counter()
    fed = 0

    async def feed(frame: np.ndarray) -> None:
        nonlocal fed
        if vclock is not None:
            vclock.t = (fed + 1) * FRAME_MS / 1000
        if pace > 0:
            wait = t0 + fed * FRAME_MS / 1000 * pace - time.perf_counter()
            if wait > 0:
                await asyncio.sleep(wait)
        else:
            # As fast as possible, with model calls treated as instant: a pending endpointing decision
            # and a pending response both finish before the next frame. Whether the agent is still
            # talking is then decided by audio time alone, so every run is the same.
            for task in (s.decision_task, s.asr_task, s.response_task):
                if task is not None and not task.done():
                    await asyncio.wait([task])
            await asyncio.sleep(0)
        await s.feed(to_pcm16(frame))
        fed += 1

    max_wait = int(settle_s * 1000 / FRAME_MS)
    for step in ep.steps:
        if step.barge_in_after_ms is not None:
            # Silence until the agent's current answer has audio out, then the scripted delay, then speech.
            for _ in range(max_wait):
                if s.turn_id in rec.audio_start_at:
                    break
                await feed(np.zeros(FRAME, dtype=np.float32))
            start = rec.audio_start_at.get(s.turn_id, clock())
            while clock() < start + step.barge_in_after_ms / 1000 - 1e-9:
                await feed(np.zeros(FRAME, dtype=np.float32))
        for frame in _frames(step.audio):
            await feed(frame)
        for frame in _frames(_silence(step.silence_after_ms)):
            await feed(frame)
    for frame in _frames(_silence(ep.tail_ms)):
        await feed(frame)
    deadline = time.perf_counter() + settle_s
    while s.response_task and not s.response_task.done() and time.perf_counter() < deadline:
        await asyncio.sleep(0.01)
    await s.close()
    return summarise(ep, s, rec)


def summarise(ep: Episode, s: Session, rec: Recorder) -> dict:
    turn_ends = [e for e in s.events if e["event"] == "turn_end"]
    done = [e for e in s.events if e["event"] == "turn_done"]
    barge = [e for e in s.events if e["event"] == "barge_in"]
    interrupts = [(q, m) for q, m in rec.messages if m["type"] == "interrupt"]
    # Audio for a turn sent after that turn was interrupted would mean cancellation leaked.
    leaked = sum(1 for q_int, m in interrupts for q, turn, _ in rec.audio if turn == m["turn"] and q > q_int)
    return {
        "id": ep.id,
        "decisions": [(e["turn"], None if e["score"] is None else round(e["score"], 4), e["wait_ms"]) for e in turn_ends],
        # turn_done is left out: when a response finishes relative to later frames is wall-clock timing.
        "events": [e["event"] for e in s.events if e["event"] != "turn_done"],
        "turns": [
            {"turn": e["turn"], "status": e["status"], "marks_ms": {k: round(v, 1) for k, v in e["marks"].items()}} for e in done
        ],
        "premature": max(0, len(turn_ends) - ep.expected_turns) if ep.expected_turns is not None else None,
        "barge_in": barge,
        "interrupts": len(interrupts),
        "audio_after_interrupt": leaked,
    }


@dataclass
class EnergyVAD:
    """Deterministic stand-in for Silero: speech probability from frame RMS. Tests and CI only."""

    threshold: float = 0.02
    calls: list = field(default_factory=list)

    def __call__(self, frame: np.ndarray) -> float:
        return 1.0 if float(np.sqrt(np.mean(frame**2))) > self.threshold else 0.0
