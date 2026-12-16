"""One voice conversation: VAD -> endpointing -> ASR -> LLM -> TTS, with barge-in.

The session is driven by audio frames. Silence is counted in frames, so every endpointing decision
depends only on the audio that arrived, and the replay harness reproduces it exactly. Model calls run
in worker threads so audio keeps flowing while they work.

ASR starts speculatively as soon as the VAD reports end of speech, whatever the endpointer, and is
dropped if the speaker resumes. A silence timer therefore overlaps with transcription, and a model
that reads the transcript waits for that same run rather than starting its own.
"""

from __future__ import annotations

import asyncio
import struct
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .budget import TraceLog, TurnTrace
from .endpoint.dataset import turn_audio
from .llm import SYSTEM_PROMPT, SentenceChunker
from .vad import FRAME, FRAME_MS, SR, VADStateMachine, speech_regions

FRAME_S = FRAME / SR


class Transport(Protocol):
    async def send_json(self, data: dict) -> None: ...
    async def send_bytes(self, data: bytes) -> None: ...


@dataclass
class Decision:
    wait_ms: float  # end the turn once silence since end of speech reaches this
    score: float | None = None
    model_ms: float = 0.0  # time to the verdict, including any wait for the transcript


class FixedEndpointer:
    def __init__(self, silence_ms: float):
        self.silence_ms = silence_ms
        self.name = f"fixed-{int(silence_ms)}ms"

    async def decide(self, audio: np.ndarray, probs: np.ndarray, language: str, transcript=None) -> Decision:
        return Decision(self.silence_ms)


class ScoredEndpointer:
    """Scores the turn once the VAD reports end of speech, then picks a wait from the score (the
    same three-tier rule as endpoint.policy.Scored, so offline and live numbers describe one policy).
    With `needs_text`, it awaits the session's speculative transcript before scoring."""

    def __init__(self, name: str, score_fn, hi: float, lo: float, mid_ms: float, fallback_ms: float, needs_text: bool = False):
        self.name, self.score_fn, self.needs_text = name, score_fn, needs_text
        self.hi, self.lo, self.mid_ms, self.fallback_ms = hi, lo, mid_ms, fallback_ms

    async def decide(self, audio: np.ndarray, probs: np.ndarray, language: str, transcript=None) -> Decision:
        """`transcript` is an async function returning this turn's asr.Transcript."""
        t0 = time.perf_counter()
        tr = await transcript() if self.needs_text and transcript is not None else None
        score = await asyncio.to_thread(self.score_fn, audio, probs, language, tr)
        wait = 0.0 if score >= self.hi else self.mid_ms if score >= self.lo else self.fallback_ms
        return Decision(wait, score, (time.perf_counter() - t0) * 1000)


def learned_scorer(model):
    """Score function for the trained endpointer: acoustic features + transcript features."""
    from .endpoint import features as F

    def score(audio: np.ndarray, probs: np.ndarray, language: str, tr) -> float:
        p, _ = model.score_one(F.acoustic(audio, speech_regions(probs)), tr.text if tr else "", language, tr.logprob if tr else 0.0)
        return p

    return score


def smart_turn_scorer(st):
    return lambda audio, probs, language, tr: st(audio)


@dataclass
class Components:
    asr: object
    llm: object
    tts: object
    endpointer: object
    vad_factory: object
    language: str = "eng"
    budget: dict | None = None
    asr_lock: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(1))
    max_turns: int | None = None


class Session:
    PREROLL_FRAMES = 10  # 320 ms of audio kept from before speech_start, so word onsets are not clipped

    def __init__(self, c: Components, transport: Transport, trace_log: TraceLog | None = None, clock=time.perf_counter):
        self.c, self.t, self.log, self.clock = c, transport, trace_log or TraceLog(None), clock
        self.vad = c.vad_factory()
        self.sm = VADStateMachine()
        self.buf = b""
        self.frame_times: deque[float] = deque(maxlen=4096)
        self.frame_base = 0  # absolute index of frame_times[0]
        self.ring: deque[np.ndarray] = deque(maxlen=self.PREROLL_FRAMES)
        self.ring_probs: deque[float] = deque(maxlen=self.PREROLL_FRAMES)
        self.turn_frames: list[np.ndarray] | None = None
        self.turn_probs: list[float] = []
        self.eos_frame = -1
        self.eos_time = 0.0
        self.decision_task: asyncio.Task | None = None
        self.decision: Decision | None = None
        self.asr_task: asyncio.Task | None = None  # speculative transcript of the current pause
        self.response_task: asyncio.Task | None = None
        self.playing_until = 0.0
        self.turn_id = 0
        self.history: list[dict] = []
        self.events: list[dict] = []  # decisions, for the replay harness and tests

    # ---- audio in ---------------------------------------------------------------------------
    async def feed(self, pcm16: bytes) -> None:
        self.buf += pcm16
        step = FRAME * 2
        while len(self.buf) >= step:
            chunk, self.buf = self.buf[:step], self.buf[step:]
            await self._frame(np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0)

    def _time_of(self, frame: int) -> float:
        return self.frame_times[frame - self.frame_base]

    async def _frame(self, x: np.ndarray) -> None:
        now = self.clock()
        if len(self.frame_times) == self.frame_times.maxlen:
            self.frame_base += 1
        self.frame_times.append(now)
        prob = self.vad(x)
        if self.turn_frames is not None:
            self.turn_frames.append(x)
            self.turn_probs.append(prob)
        else:
            self.ring.append(x)
            self.ring_probs.append(prob)
        ev = self.sm.push(prob)
        if ev and ev.kind == "speech_start":
            if self.speaking():
                await self.barge_in(ev)
            if self.turn_frames is None:
                # Keep the VAD's own probabilities for the pre-roll, as the offline features see them
                # (VAD over the whole clip): zeros here would move the first speech region late.
                self.turn_frames, self.turn_probs = list(self.ring), list(self.ring_probs)
                self.ring.clear()
                self.ring_probs.clear()
            elif self.decision_task is not None:
                self._note("resume", frame=ev.frame, silence_ms=(ev.speech_frame - self.eos_frame - 1) * FRAME_MS)
                self.decision_task.cancel()
                if self.asr_task is not None:
                    self.asr_task.cancel()
                self.decision_task, self.decision, self.asr_task = None, None, None
        elif ev and ev.kind == "speech_end" and self.turn_frames is not None:
            self.eos_frame = ev.speech_frame
            self.eos_time = self._time_of(ev.speech_frame)  # a frame arrives when its audio ends
            self._note("vad_end", frame=ev.frame, eos_frame=ev.speech_frame)
            audio, probs = np.concatenate(self.turn_frames), np.array(self.turn_probs)
            self.asr_task = asyncio.create_task(self._transcribe(turn_audio(audio, speech_regions(probs))))
            self.decision_task = asyncio.create_task(self._decide(audio, probs, self.asr_task))
        await self._maybe_end()

    def silence_ms(self) -> float:
        return (self.sm.frame - self.eos_frame) * FRAME_MS if self.eos_frame >= 0 else 0.0

    async def _transcribe(self, audio: np.ndarray):
        """ASR of the turn so far. Returns (transcript, start, end) clock readings. A cancelled run
        keeps the ASR lock until its worker thread finishes, so abandoned work never overlaps the next."""
        from .asr import LANG_CODES

        async with self.c.asr_lock:
            t0 = self.clock()
            work = asyncio.ensure_future(asyncio.to_thread(self.c.asr, audio, LANG_CODES.get(self.c.language, "en")))
            try:
                tr = await asyncio.shield(work)
            except asyncio.CancelledError:
                await asyncio.wait([work])
                raise
            return tr, t0, self.clock()

    async def _decide(self, audio: np.ndarray, probs: np.ndarray, asr_task: asyncio.Task) -> None:
        async def transcript():
            return (await asyncio.shield(asr_task))[0]

        try:
            d = await self.c.endpointer.decide(audio, probs, self.c.language, transcript)
        except Exception as e:  # a failed ASR or scorer must not leave the turn hanging with no reply
            await self._abandon_turn(f"error: {type(e).__name__}: {e}")
            return
        self.decision = d
        await self._maybe_end()

    async def _abandon_turn(self, status: str) -> None:
        """Drop the pending turn so the next utterance starts afresh, and tell the client why."""
        self._note("turn_error", status=status, frame=self.sm.frame)
        if self.asr_task is not None and not self.asr_task.done():
            self.asr_task.cancel()
        self.turn_frames, self.turn_probs, self.decision, self.decision_task, self.asr_task = None, [], None, None, None
        await self.t.send_json({"type": "error", "turn": None, "message": status})

    async def _maybe_end(self) -> None:
        d = self.decision
        if d is None or self.turn_frames is None or self.sm.in_speech:
            return
        if self.silence_ms() + 1e-6 >= d.wait_ms:
            await self._end_turn(d)

    # ---- turn end and response ---------------------------------------------------------------
    async def _end_turn(self, d: Decision) -> None:
        self.turn_id += 1
        trace = TurnTrace(self.turn_id, self.eos_time, self.clock, self.c.budget)
        trace.attrs.update(
            policy=self.c.endpointer.name,
            score=d.score,
            wait_ms=d.wait_ms,
            model_ms=round(d.model_ms, 1),
            silence_frames=self.sm.frame - self.eos_frame,
        )
        trace.end(trace.start("endpoint", at_ms=0.0), policy=self.c.endpointer.name)
        trace.mark("endpoint")
        asr_task = self.asr_task
        self._note("turn_end", turn=self.turn_id, score=d.score, wait_ms=d.wait_ms, frame=self.sm.frame)
        self.turn_frames, self.turn_probs, self.decision, self.decision_task, self.asr_task = None, [], None, None, None
        await self.t.send_json({"type": "turn_end", "turn": self.turn_id, "policy": self.c.endpointer.name, "score": d.score})
        if self.c.max_turns and self.turn_id > self.c.max_turns:
            await self.t.send_json({"type": "limit", "reason": "demo turn limit reached"})
            return
        self.response_task = asyncio.create_task(self._respond(self.turn_id, asr_task, trace))

    async def _respond(self, turn: int, asr_task: asyncio.Task, trace: TurnTrace) -> None:
        spoken: list[str] = []
        status = "done"
        try:
            # Shielded: a barge-in must not wait for an ASR thread to finish (the ASR task is cancelled below).
            tr, t0, t1 = await asyncio.shield(asr_task)
            at = [(t - trace.origin) * 1000 for t in (t0, t1)]
            trace.end(trace.start("asr", at_ms=at[0]), at_ms=at[1], model_s=round(tr.seconds, 3))
            trace.mark("asr", at_ms=max(at[1], trace.marks["endpoint"]))  # transcript in hand and turn over
            trace.attrs["transcript"] = tr.text
            await self.t.send_json({"type": "transcript", "turn": turn, "text": tr.text, "t_ms": round(trace.now_ms(), 1)})
            if not tr.text.strip():
                status = "empty"
                return
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, *self.history[-6:], {"role": "user", "content": tr.text}]
            queue: asyncio.Queue[str | None] = asyncio.Queue()
            producer = asyncio.create_task(self._generate(messages, queue, trace))
            try:
                await self._speak(turn, queue, trace, spoken)
            finally:
                producer.cancel()
            self.history += [{"role": "user", "content": tr.text}, {"role": "assistant", "content": " ".join(spoken)}]
        except asyncio.CancelledError:
            status = "interrupted"
            asr_task.cancel()
            raise
        except Exception as e:  # an outage must end the turn visibly, not hang the session
            status = f"error: {type(e).__name__}: {e}"
            await self.t.send_json({"type": "error", "turn": turn, "message": status})
        finally:
            trace.attrs.update(status=status, spoken=" ".join(spoken), llm_source=getattr(self.c.llm, "last_source", ""))
            self.log.write(trace)
            self._note("turn_done", turn=turn, status=status, marks=dict(trace.marks))
            if status != "interrupted":
                await self.t.send_json({"type": "metrics", "turn": turn, **trace.summary(), "spans": trace.otel()})

    async def _generate(self, messages: list[dict], queue: asyncio.Queue, trace: TurnTrace) -> None:
        chunker = SentenceChunker()
        span = trace.start("llm")
        try:
            async for delta in self.c.llm.stream(messages):
                trace.mark("llm_first_token")
                for chunk in chunker.push(delta):
                    await queue.put(chunk)
            tail = chunker.flush()
            if tail:
                await queue.put(tail)
        except Exception as e:
            await queue.put(e)
        finally:
            trace.end(span)
            await queue.put(None)

    async def _speak(self, turn: int, queue: asyncio.Queue, trace: TurnTrace, spoken: list[str]) -> None:
        span = trace.start("tts")
        while (chunk := await queue.get()) is not None:
            if isinstance(chunk, Exception):
                raise chunk
            pcm = await asyncio.to_thread(self.c.tts, chunk)
            first = "tts_first_audio" not in trace.marks
            trace.mark("tts_first_audio")
            if first:
                await self.t.send_json(
                    {
                        "type": "audio_start",
                        "turn": turn,
                        "sample_rate": self.c.tts.sample_rate,
                        "t_ms": round(trace.marks["tts_first_audio"], 1),
                    }
                )
            dur = len(pcm) / 2 / self.c.tts.sample_rate
            self.playing_until = max(self.playing_until, self.clock()) + dur
            await self.t.send_bytes(struct.pack("<I", turn) + pcm)
            spoken.append(chunk)
            await self.t.send_json({"type": "agent_text", "turn": turn, "text": chunk})
        trace.end(span)

    # ---- barge-in ----------------------------------------------------------------------------
    def speaking(self) -> bool:
        busy = self.response_task is not None and not self.response_task.done()
        return busy or self.clock() < self.playing_until

    async def barge_in(self, ev) -> dict:
        """The user started talking over the agent: cancel generation and synthesis, tell the client
        to drop queued audio. Returns the timing of the cancellation."""
        onset = self._time_of(ev.speech_frame)
        detected = self.clock()
        task = self.response_task
        generating = task is not None and not task.done()
        if generating:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self.playing_until = 0.0
        await self.t.send_json({"type": "interrupt", "turn": self.turn_id})
        done = self.clock()
        info = {
            "turn": self.turn_id,
            "onset_to_detect_ms": round((detected - onset) * 1000, 2),
            "detect_to_cancel_ms": round((done - detected) * 1000, 2),
            "onset_to_cancel_ms": round((done - onset) * 1000, 2),
            "was_generating": generating,
        }
        self._note("barge_in", **info)
        if self.log.path:
            self.log.write_raw({"type": "barge_in", **info})
        return info

    def _note(self, kind: str, **kw) -> None:
        self.events.append({"event": kind, **kw})

    async def close(self) -> None:
        for task in (self.decision_task, self.asr_task, self.response_task):
            if task is not None and not task.done():
                task.cancel()
