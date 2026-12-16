"""FastAPI app: serves the web client and one WebSocket per conversation.

Protocol (all audio little-endian 16-bit mono PCM):

    client -> server  binary   16 kHz microphone audio, any chunk size
                      text     {"type": "playback", "turn": n, "delay_ms": x}   first audio actually playing
    server -> client  text     ready | turn_end | transcript | audio_start | agent_text | interrupt | metrics | limit | error
                      binary   4-byte turn id + PCM at the rate given in audio_start
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .agent import Components, FixedEndpointer, ScoredEndpointer, Session, learned_scorer, smart_turn_scorer
from .budget import TraceLog

STATIC = Path(__file__).parent / "static"
MODEL_DIR = Path(__file__).parent / "models"


@dataclass
class ServeConfig:
    policy: str = "learned"  # learned | smart-turn | fixed-<ms>
    llm_mode: str = "auto"  # auto | replay | live | demo
    llm_cache: str = "recordings/llm"
    asr: str = "base"  # faster-whisper size, or "groq"
    tts: str = "piper"  # piper | tone
    voice: str = "ljspeech"  # Piper voice, see tts.VOICES
    traces: str | None = "traces/turns.jsonl"
    log_text: bool = False  # also write transcripts and replies to the trace file (off: visitors' words are not kept)
    trust_proxy: bool = False  # take the client IP from the last X-Forwarded-For hop (set on Hugging Face Spaces)
    sessions_per_ip: int = 5  # new conversations per IP per window
    window_s: float = 600.0
    max_concurrent: int = 2
    max_session_s: float = 180.0
    max_turns: int | None = 20
    extra: dict = field(default_factory=dict)


def load_policy(name: str = "endpointer") -> dict:
    return json.loads((MODEL_DIR / f"{name}.json").read_text())


def make_endpointer(policy: str):
    if policy.startswith("fixed-"):
        return FixedEndpointer(float(policy.removeprefix("fixed-").removesuffix("ms")))
    if policy == "learned":
        from .endpoint.model import Endpointer

        cfg = load_policy()
        model = Endpointer.load(MODEL_DIR / "endpointer.pkl", cfg.get("sklearn_version"))
        return ScoredEndpointer(
            "learned", learned_scorer(model), cfg["hi"], cfg["lo"], cfg["mid_ms"], cfg["fallback_ms"], needs_text=model.needs_text
        )
    if policy == "smart-turn":
        from .endpoint.smartturn import SmartTurn

        cfg = load_policy("smart_turn")
        return ScoredEndpointer("smart-turn", smart_turn_scorer(SmartTurn()), cfg["hi"], cfg["lo"], cfg["mid_ms"], cfg["fallback_ms"])
    raise ValueError(f"unknown policy {policy!r}")


def build_components(cfg: ServeConfig) -> Components:
    from .asr import GroqWhisper, LocalWhisper
    from .llm import DemoLLM, RecordedLLM
    from .tts import PiperTTS, ToneTTS
    from .vad import SileroVAD

    asr = GroqWhisper() if cfg.asr == "groq" else LocalWhisper(cfg.asr, threads=2)
    llm = DemoLLM(cfg.llm_cache) if cfg.llm_mode == "demo" else RecordedLLM(cfg.llm_cache, mode=cfg.llm_mode)
    tts = ToneTTS() if cfg.tts == "tone" else PiperTTS(voice=cfg.voice)
    return Components(
        asr=asr, llm=llm, tts=tts, endpointer=make_endpointer(cfg.policy), vad_factory=SileroVAD, max_turns=cfg.max_turns
    )


class RateLimiter:
    """Sliding-window count of new sessions per key, plus a cap on sessions open at once."""

    def __init__(self, per_key: int, window_s: float, max_concurrent: int, clock=time.monotonic):
        self.per_key, self.window_s, self.max_concurrent, self.clock = per_key, window_s, max_concurrent, clock
        self.starts: dict[str, deque[float]] = defaultdict(deque)
        self.open = 0

    def acquire(self, key: str) -> str | None:
        """None if the session may start (and counts it), else the reason it may not."""
        now = self.clock()
        q = self.starts[key]
        while q and now - q[0] > self.window_s:
            q.popleft()
        if self.open >= self.max_concurrent:
            return "server busy: too many conversations right now"
        if len(q) >= self.per_key:
            return f"rate limit: {self.per_key} conversations per {int(self.window_s / 60)} minutes"
        q.append(now)
        self.open += 1
        return None

    def release(self) -> None:
        self.open = max(0, self.open - 1)


def client_ip(headers, client, trust_proxy: bool) -> str:
    """With a trusted proxy in front, the client is the hop that proxy appended: the rightmost entry of
    X-Forwarded-For. Entries to its left come from the client itself and can be anything."""
    if trust_proxy and (xff := headers.get("x-forwarded-for")):
        hops = [h.strip() for h in xff.split(",") if h.strip()]
        if hops:
            return hops[-1]
    return client.host if client else "unknown"


class WSTransport:
    def __init__(self, ws):
        self.ws = ws

    async def send_json(self, data: dict) -> None:
        await self.ws.send_text(json.dumps(data))

    async def send_bytes(self, data: bytes) -> None:
        await self.ws.send_bytes(data)


def create_app(cfg: ServeConfig | None = None, components_factory=None, preload: bool = False) -> FastAPI:
    """`preload` loads the models at startup instead of on the first conversation."""
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(_app):
        if preload:
            await asyncio.to_thread(components)
        yield

    cfg = cfg or ServeConfig()
    app = FastAPI(title="turnline", lifespan=lifespan)
    limiter = RateLimiter(cfg.sessions_per_ip, cfg.window_s, cfg.max_concurrent)
    log = TraceLog(cfg.traces, keep_text=cfg.log_text)
    state: dict = {}

    def components() -> Components:
        if "c" not in state:
            state["c"] = (components_factory or build_components)(cfg)
        return state["c"]

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    @app.get("/api/config")
    def config():
        return {
            "policy": cfg.policy,
            "llm_mode": cfg.llm_mode,
            "demo": cfg.llm_mode in ("demo", "replay"),
            "max_session_s": cfg.max_session_s,
            "max_turns": cfg.max_turns,
        }

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        reason = limiter.acquire(client_ip(ws.headers, ws.client, cfg.trust_proxy))
        await ws.accept()
        if reason:
            await ws.send_text(json.dumps({"type": "limit", "reason": reason}))
            await ws.close(code=1013)
            return
        session = None
        try:
            c = await asyncio.to_thread(components)
            session = Session(c, WSTransport(ws), log)
            await ws.send_text(
                json.dumps(
                    {
                        "type": "ready",
                        "policy": c.endpointer.name,
                        "llm_mode": cfg.llm_mode,
                        "sample_rate": 16000,
                        "max_session_s": cfg.max_session_s,
                    }
                )
            )
            deadline = time.monotonic() + cfg.max_session_s
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    await ws.send_text(json.dumps({"type": "limit", "reason": "demo session time limit reached"}))
                    break
                msg = await asyncio.wait_for(ws.receive(), timeout=left)
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes"):
                    await session.feed(msg["bytes"])
                elif msg.get("text"):
                    data = json.loads(msg["text"])
                    if data.get("type") == "playback":
                        log.write_raw({"type": "playback", "turn": data.get("turn"), "delay_ms": data.get("delay_ms")})
        except (TimeoutError, WebSocketDisconnect):
            pass
        finally:
            limiter.release()
            if session:
                await session.close()
            try:
                await ws.close()
            except RuntimeError:
                pass

    if STATIC.exists():
        app.mount("/assets", StaticFiles(directory=STATIC / "assets"), name="assets")

        @app.get("/")
        def index():
            return FileResponse(STATIC / "index.html")
    else:

        @app.get("/")
        def index():
            return JSONResponse({"message": "web client not built: run `npm run build` in web/"})

    return app
