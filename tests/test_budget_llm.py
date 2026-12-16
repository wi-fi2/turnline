import asyncio
import json

import pytest

from turnline.budget import TraceLog, TurnTrace, percentiles, read, stage_durations
from turnline.llm import DemoLLM, RecordedLLM, SentenceChunker, cache_key


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def test_marks_are_relative_to_end_of_speech_and_first_value_wins():
    clk = Clock()
    tr = TurnTrace(1, origin=100.0, clock=clk, budget={"endpoint": 300, "asr": 600})
    clk.t = 100.25
    tr.mark("endpoint")
    clk.t = 100.9
    tr.mark("endpoint")
    tr.mark("asr")
    assert tr.marks == {"endpoint": pytest.approx(250), "asr": pytest.approx(900)}
    assert tr.over_budget() == ["asr"]


def test_spans_and_trace_log_round_trip(tmp_path):
    clk = Clock()
    tr = TurnTrace(3, origin=100.0, clock=clk)
    s = tr.start("llm", at_ms=10)
    clk.t = 100.5
    tr.end(s, tokens=4)
    tr.mark("llm_first_token", 120)
    log = TraceLog(tmp_path / "t.jsonl")
    log.write(tr)
    log.write_raw({"type": "barge_in", "onset_to_cancel_ms": 120})
    turns = read(tmp_path / "t.jsonl")
    assert len(turns) == 1 and turns[0]["spans"][0]["name"] == "llm" and turns[0]["spans"][0]["end_ms"] == 500
    assert read(tmp_path / "t.jsonl", "barge_in")[0]["onset_to_cancel_ms"] == 120


def test_percentiles_skip_turns_that_never_reached_a_stage():
    turns = [{"marks_ms": {"endpoint": e, "asr": e + 100}} for e in (100, 200, 300)] + [{"marks_ms": {"endpoint": 400}}]
    p = percentiles(turns)
    assert p["endpoint"]["n"] == 4 and p["asr"]["n"] == 3 and p["asr"]["p50"] == 300
    assert stage_durations(turns)["endpoint->asr"]["p50"] == 100


def chunks(text_parts, **kw):
    c = SentenceChunker(**kw)
    out = [x for p in text_parts for x in c.push(p)]
    tail = c.flush()
    return out + ([tail] if tail else [])


def test_chunker_cuts_sentences_and_an_early_first_clause():
    parts = ["Sure, the ", "nearest one ", "is on Main Road. ", "It closes at 9.30 tonight. ", "Want ", "directions?"]
    assert chunks(parts) == ["Sure, the nearest one is on Main Road.", "It closes at 9.30 tonight.", "Want directions?"]
    assert chunks(["Well, I think so, yes. Ok"], first_min_words=2) == [
        "Well, I think so,",
        "yes. Ok",
    ]  # "yes." alone is too short to send
    assert chunks(["Dr. Rao is in. ", "Room 4."]) == ["Dr. Rao is in.", "Room 4."]


async def test_recording_replays_deltas_with_recorded_timing(tmp_path):
    msgs = [{"role": "user", "content": "hi"}]
    llm = RecordedLLM(tmp_path, model="m", mode="replay")
    path = tmp_path / f"{cache_key('m', msgs)[:32]}.json"
    path.write_text(json.dumps({"model": "m", "messages": msgs, "deltas": [[50.0, "Hel"], [80.0, "lo."]]}))
    t0 = asyncio.get_running_loop().time()
    out = [d async for d in llm.stream(msgs)]
    assert out == ["Hel", "lo."] and asyncio.get_running_loop().time() - t0 >= 0.075
    with pytest.raises(KeyError):
        [d async for d in llm.stream([{"role": "user", "content": "other"}])]


async def test_live_mode_records_what_it_streamed(tmp_path, monkeypatch):
    llm = RecordedLLM(tmp_path, model="m", mode="auto")

    async def fake_live(messages):
        for d in ("a", "b"):
            yield d

    monkeypatch.setattr(llm, "_live", fake_live)
    msgs = [{"role": "user", "content": "x"}]
    assert [d async for d in llm.stream(msgs)] == ["a", "b"] and llm.last_source == "live"
    assert llm.has(msgs) and [d async for d in llm.stream(msgs)] == ["a", "b"] and llm.last_source == "replay"


async def test_demo_answers_with_the_closest_recorded_prompt(tmp_path):
    for i, (q, a) in enumerate([("what is the weather today", "Sunny."), ("book a table for two", "Done.")]):
        (tmp_path / f"{i}.json").write_text(json.dumps({"messages": [{"role": "user", "content": q}], "deltas": [[0, a]]}))
    demo = DemoLLM(tmp_path, speed=0)
    assert [d async for d in demo.stream([{"role": "user", "content": "can you book me a table"}])] == ["Done."]


async def test_trace_log_leaves_out_what_was_said_unless_asked(tmp_path):
    from conftest import components, tone
    from turnline.agent import FixedEndpointer
    from turnline.replay import Episode, Step, run_episode

    for keep in (False, True):
        path = tmp_path / f"turns-{keep}.jsonl"
        ep = Episode("t", [Step(tone(800), 1500)], expected_turns=1, tail_ms=3000)
        await run_episode(ep, components(FixedEndpointer(400)), pace=0, log=TraceLog(path, keep_text=keep))
        (rec,) = read(path)
        assert rec["status"] == "done" and "endpoint" in rec["marks_ms"]
        assert ("transcript" in rec and "spoken" in rec) == keep
