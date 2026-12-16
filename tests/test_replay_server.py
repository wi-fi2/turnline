import json

import numpy as np

from conftest import FakeLLM, components, scored, silence, tone
from turnline.agent import FixedEndpointer
from turnline.audio import to_pcm16
from turnline.replay import Episode, Step, run_episode
from turnline.server import RateLimiter, ServeConfig, client_ip, create_app


def script(rng):
    """A seeded mix: a short pause the speaker resumes from, low noise, then a barge-in."""
    noisy = (rng.standard_normal(4800) * 0.005).astype(np.float32)  # 300 ms, below the energy VAD threshold
    return Episode(
        "mix",
        [
            Step(tone(500), 300),
            Step(tone(400), 0),
            Step(noisy, 0),
            Step(tone(600), 0, barge_in_after_ms=96),
            Step(tone(500), 1200),
        ],
        expected_turns=2,
    )


async def test_replay_is_deterministic():
    runs = []
    for _ in range(2):
        c = components(scored(score=0.55, hi=0.9, lo=0.5, mid=480, fallback=1000), llm=FakeLLM(delay=0.005))
        res = await run_episode(script(np.random.default_rng(7)), c, pace=0)
        runs.append({k: res[k] for k in ("decisions", "events", "premature", "interrupts", "audio_after_interrupt")})
    assert runs[0] == runs[1]
    assert runs[0]["interrupts"] == 1 and runs[0]["audio_after_interrupt"] == 0


def test_rate_limiter_window_and_concurrency():
    now = [0.0]
    rl = RateLimiter(per_key=2, window_s=60, max_concurrent=3, clock=lambda: now[0])
    assert rl.acquire("a") is None and rl.acquire("a") is None
    assert "rate limit" in rl.acquire("a")
    assert rl.acquire("b") is None
    assert "busy" in rl.acquire("c")
    rl.release()
    now[0] = 61
    assert rl.acquire("a") is None


def test_client_ip_trusts_forwarded_header_only_when_told():
    class C:
        host = "10.0.0.1"

    h = {"x-forwarded-for": "203.0.113.9"}
    assert client_ip(h, C(), trust_proxy=True) == "203.0.113.9"
    assert client_ip(h, C(), trust_proxy=False) == "10.0.0.1"


def test_client_ip_ignores_hops_the_client_wrote_itself():
    class C:
        host = "10.0.0.1"

    # A client sends its own X-Forwarded-For to dodge the per-IP limit; the proxy appends the real address.
    for spoofed in ("1.2.3.4", "1.2.3.4, 5.6.7.8", " , "):
        h = {"x-forwarded-for": f"{spoofed}, 198.51.100.7"}
        assert client_ip(h, C(), trust_proxy=True) == "198.51.100.7"
    assert client_ip({"x-forwarded-for": " , "}, C(), trust_proxy=True) == "10.0.0.1"


def _client(**kw):
    from fastapi.testclient import TestClient

    cfg = ServeConfig(traces=None, **kw)
    return TestClient(create_app(cfg, components_factory=lambda _: components(FixedEndpointer(300), llm=FakeLLM())))


def test_websocket_protocol_end_to_end():
    with _client() as client, client.websocket_connect("/ws") as ws:
        assert json.loads(ws.receive_text())["type"] == "ready"
        pcm = to_pcm16(np.concatenate([tone(700), silence(900)]))
        for i in range(0, len(pcm), 1280):  # 40 ms chunks, not aligned to VAD frames
            ws.send_bytes(pcm[i : i + 1280])
        seen, audio = [], []
        while "metrics" not in seen:
            msg = ws.receive()
            if msg.get("bytes"):
                audio.append(int.from_bytes(msg["bytes"][:4], "little"))
            else:
                seen.append(json.loads(msg["text"])["type"])
        assert seen[:3] == ["turn_end", "transcript", "audio_start"] and set(audio) == {1}


def test_websocket_rate_limit_message():
    with _client(sessions_per_ip=1) as client:
        with client.websocket_connect("/ws") as ws:
            assert json.loads(ws.receive_text())["type"] == "ready"
        with client.websocket_connect("/ws") as ws:
            msg = json.loads(ws.receive_text())
            assert msg["type"] == "limit" and "rate limit" in msg["reason"]
