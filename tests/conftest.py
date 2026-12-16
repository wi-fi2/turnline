import asyncio

import numpy as np
import pytest

from turnline.agent import Components, FixedEndpointer, ScoredEndpointer
from turnline.asr import Transcript
from turnline.replay import EnergyVAD, Step
from turnline.tts import ToneTTS

SR = 16_000


def tone(ms: float, amp: float = 0.3, f0: float = 180.0) -> np.ndarray:
    """A loud tone: 'speech' for the energy VAD used in tests."""
    t = np.arange(int(SR * ms / 1000)) / SR
    return (amp * np.sin(2 * np.pi * f0 * t)).astype(np.float32)


def silence(ms: float) -> np.ndarray:
    return np.zeros(int(SR * ms / 1000), dtype=np.float32)


class FakeASR:
    name = "fake"

    def __init__(self, text: str = "what time is it"):
        self.text, self.calls = text, 0

    def __call__(self, audio, language="en"):
        self.calls += 1
        return Transcript(self.text, -0.1, 0.0)


class FakeLLM:
    """Streams fixed deltas, optionally slowly; records whether the stream was closed early."""

    last_source = "fake"

    def __init__(self, deltas=("It is ", "three o'clock. ", "Anything ", "else?"), delay: float = 0.0):
        self.deltas, self.delay = list(deltas), delay
        self.started = self.finished = self.closed_early = 0

    async def stream(self, messages):
        self.started += 1
        done = False
        try:
            for d in self.deltas:
                if self.delay:
                    await asyncio.sleep(self.delay)
                yield d
            done = True
            self.finished += 1
        finally:
            if not done:
                self.closed_early += 1


def components(endpointer=None, llm=None, asr=None, **kw) -> Components:
    return Components(
        asr=asr or FakeASR(),
        llm=llm or FakeLLM(),
        tts=ToneTTS(),
        endpointer=endpointer or FixedEndpointer(500),
        vad_factory=EnergyVAD,
        **kw,
    )


def scored(hi=0.8, lo=0.5, mid=600, fallback=1200, score=0.9):
    return ScoredEndpointer("test", lambda audio, probs, lang: (score, None), hi, lo, mid, fallback)


@pytest.fixture
def make_components():
    return components


@pytest.fixture
def speech_step():
    return lambda ms=800, after=0: Step(tone(ms), silence_after_ms=after)
