"""Streaming LLM with an on-disk recording cache, and the sentence chunker that feeds TTS.

Every live response is recorded with the time each delta arrived. A cache hit replays the deltas
with the recorded timing, so replayed runs keep the real time-to-first-token without calling the
API, and CI and the keyless demo run with no key at all.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from collections.abc import AsyncIterator
from pathlib import Path

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_EXTRA = {"reasoning_effort": "low", "include_reasoning": False}
SYSTEM_PROMPT = (
    "You are a voice assistant. Your reply is spoken aloud, so answer in one to three short sentences of "
    "plain speech: no lists, markdown, emoji or URLs. If the user seems cut off mid-sentence, answer what you can."
)


def cache_key(model: str, messages: list[dict]) -> str:
    return hashlib.sha256(json.dumps({"model": model, "messages": messages}, sort_keys=True).encode()).hexdigest()


class RecordedLLM:
    """`stream(messages)` yields text deltas.

    mode "auto": replay a recording if there is one, else call the API and record.
    mode "replay": recordings only; a miss raises KeyError (CI and the keyless demo use this).
    mode "live": always call the API, and record.
    """

    def __init__(
        self,
        cache_dir: str | os.PathLike,
        model: str = GROQ_MODEL,
        mode: str = "auto",
        speed: float = 1.0,
        api_key_env: str = "GROQ_API_KEY",
        url: str = GROQ_URL,
        max_tokens: int = 400,
        extra_body: dict | None = None,
    ):
        self.dir = Path(cache_dir)
        self.model, self.mode, self.speed = model, mode, speed
        self.api_key_env, self.url, self.max_tokens = api_key_env, url, max_tokens
        self.extra_body = GROQ_EXTRA if extra_body is None and model == GROQ_MODEL else (extra_body or {})
        self.last_source = ""
        self._client = None  # kept open so later turns skip the TCP and TLS handshakes

    def _path(self, messages: list[dict]) -> Path:
        return self.dir / f"{cache_key(self.model, messages)[:32]}.json"

    def has(self, messages: list[dict]) -> bool:
        return self._path(messages).exists()

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        path = self._path(messages)
        if self.mode != "live" and path.exists():
            self.last_source = "replay"
            rec = json.loads(path.read_text())
            t0 = time.perf_counter()
            for t_ms, delta in rec["deltas"]:
                wait = t_ms / 1000 * self.speed - (time.perf_counter() - t0)
                if wait > 0:
                    await asyncio.sleep(wait)
                yield delta
            return
        if self.mode == "replay":
            raise KeyError(f"no recording for this conversation ({path.name})")
        self.last_source = "live"
        deltas: list[tuple[float, str]] = []
        t0 = time.perf_counter()
        async for delta in self._live(messages):
            deltas.append((round((time.perf_counter() - t0) * 1000, 1), delta))
            yield delta
        self.dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"model": self.model, "messages": messages, "deltas": deltas}, indent=0))

    async def _live(self, messages: list[dict]) -> AsyncIterator[str]:
        import httpx

        from .paths import async_http_client

        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(f"{self.api_key_env} is not set and there is no recording for this conversation")
        body = {"model": self.model, "messages": messages, "stream": True, "temperature": 0, "max_tokens": self.max_tokens}
        body.update(self.extra_body)
        if self._client is None:
            self._client = async_http_client(timeout=httpx.Timeout(20.0, connect=5.0))
        # Cancelling the consuming task closes this stream, which closes the HTTP response: barge-in
        # stops generation on the provider's side too, not just playback.
        async with self._client.stream("POST", self.url, json=body, headers={"Authorization": f"Bearer {key}"}) as r:
            if r.status_code != 200:
                raise RuntimeError(f"LLM HTTP {r.status_code}: {(await r.aread())[:200]!r}")
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                choices = json.loads(line[6:]).get("choices") or [{}]
                delta = choices[0].get("delta", {}).get("content")
                if delta:
                    yield delta


class DemoLLM:
    """Keyless demo: answers with the recorded reply whose prompt shares the most words with what the
    user said. It says so in the UI; nothing is generated."""

    def __init__(self, cache_dir: str | os.PathLike, speed: float = 1.0):
        self.records = [json.loads(p.read_text()) for p in sorted(Path(cache_dir).glob("*.json"))]
        self.speed = speed
        self.last_source = "demo"

    def _closest(self, text: str) -> dict:
        words = set(re.findall(r"\w+", text.lower()))

        def overlap(rec):
            user = next((m["content"] for m in reversed(rec["messages"]) if m["role"] == "user"), "")
            return len(words & set(re.findall(r"\w+", user.lower())))

        return max(self.records, key=overlap)

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        if not self.records:
            yield "Demo mode has no recorded replies yet."
            return
        rec = self._closest(messages[-1]["content"])
        t0 = time.perf_counter()
        for t_ms, delta in rec["deltas"]:
            wait = t_ms / 1000 * self.speed - (time.perf_counter() - t0)
            if wait > 0:
                await asyncio.sleep(wait)
            yield delta


_ABBREV = {"mr", "mrs", "ms", "dr", "st", "vs", "etc", "e.g", "i.e", "approx", "no"}


class SentenceChunker:
    """Cuts a token stream into speakable chunks: whole sentences, except that the first chunk may end
    at a comma once it has `first_min_words` words, to get the first audio out sooner."""

    def __init__(self, first_min_words: int = 4, min_words: int = 2):
        self.buf = ""
        self.first = True
        self.first_min_words, self.min_words = first_min_words, min_words

    def _cut(self) -> int:
        for m in re.finditer(r"[.!?…]+[\"')\]]*(?=\s)|[,;:](?=\s)", self.buf):
            piece = self.buf[: m.end()]
            words = piece.split()
            if m.group(0)[0] in ",;:":
                if self.first and len(words) >= self.first_min_words:
                    return m.end()
                continue
            last = words[-1].rstrip(".!?…\"')]").lower() if words else ""
            if last in _ABBREV or len(words) < self.min_words:
                continue
            return m.end()
        return -1

    def push(self, delta: str) -> list[str]:
        self.buf += delta
        out = []
        while (i := self._cut()) > 0:
            chunk, self.buf = self.buf[:i].strip(), self.buf[i:].lstrip()
            if chunk:
                out.append(chunk)
                self.first = False
        return out

    def flush(self) -> str | None:
        chunk, self.buf = self.buf.strip(), ""
        return chunk or None
