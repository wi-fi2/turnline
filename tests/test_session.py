"""The conversation state machine, end to end with deterministic stand-ins for the models."""

import asyncio

import numpy as np

from conftest import FakeLLM, components, scored, silence, tone
from turnline.agent import FixedEndpointer
from turnline.replay import Episode, Step, run_episode


def episode(*steps, expected=1, tail=3000):
    return Episode("t", list(steps), expected_turns=expected, tail_ms=tail)


def frames_between(events, a, b):
    ea = next(e for e in events if e["event"] == a)
    eb = next(e for e in events if e["event"] == b)
    return eb["frame"] - ea.get("eos_frame", ea["frame"])


async def run(ep, c):
    from turnline.agent import Session  # noqa: F401  (imported for clarity of what is under test)

    return await run_episode(ep, c, pace=0)


async def test_fixed_timeout_ends_turn_after_exactly_that_much_silence():
    c = components(FixedEndpointer(500))
    res = await run_episode(episode(Step(tone(800), 1500)), c, pace=0)
    assert res["decisions"] == [(1, None, 500.0)] and res["premature"] == 0
    assert res["turns"][0]["status"] == "done"


async def test_turn_end_frame_matches_the_offline_timer():
    from turnline.agent import Session
    from turnline.replay import Recorder

    c = components(FixedEndpointer(700))
    s = Session(c, Recorder())
    for x in (tone(800), silence(1500)):
        for i in range(0, len(x), 512):
            await s.feed((np.clip(x[i : i + 512], -1, 1) * 32767).astype("<i2").tobytes())
            await asyncio.sleep(0)  # a live loop yields while it waits for the next frame
    vad_end = next(e for e in s.events if e["event"] == "vad_end")
    turn_end = next(e for e in s.events if e["event"] == "turn_end")
    assert (turn_end["frame"] - vad_end["eos_frame"]) * 32 == 704  # the same 32 ms quantisation as policy.quantise(700)
    await s.close()


async def test_pause_shorter_than_timeout_continues_the_same_turn():
    c = components(FixedEndpointer(700))
    res = await run_episode(episode(Step(tone(600), 400), Step(tone(600), 1500)), c, pace=0)
    assert res["events"].count("turn_end") == 1 and "resume" in res["events"] and res["premature"] == 0


async def test_pause_longer_than_timeout_is_a_premature_cutoff():
    c = components(FixedEndpointer(300))
    res = await run_episode(episode(Step(tone(600), 500), Step(tone(600), 1500)), c, pace=0)
    assert res["premature"] == 1


async def test_confident_model_ends_turn_at_first_check_and_unsure_model_waits_for_fallback():
    fast = await run_episode(episode(Step(tone(800), 2000)), components(scored(score=0.95)), pace=0)
    slow = await run_episode(episode(Step(tone(800), 2000)), components(scored(score=0.1)), pace=0)
    mid = await run_episode(episode(Step(tone(800), 2000)), components(scored(score=0.6)), pace=0)
    assert [r["decisions"][0][2] for r in (fast, slow, mid)] == [0.0, 1200.0, 600.0]


async def test_speech_during_a_pending_decision_cancels_it():
    c = components(scored(score=0.1, fallback=1200))
    res = await run_episode(episode(Step(tone(600), 600), Step(tone(600), 2000)), c, pace=0)
    assert res["events"].count("resume") == 1 and res["events"].count("turn_end") == 1 and res["premature"] == 0


async def test_barge_in_cancels_generation_and_no_audio_follows_the_interrupt():
    llm = FakeLLM(deltas=["Here is a long answer. "] + ["more words "] * 30 + ["end."], delay=0.02)
    c = components(FixedEndpointer(300), llm=llm)
    ep = episode(Step(tone(700), 0), Step(tone(700), 0, barge_in_after_ms=64), expected=2, tail=1500)
    # Wall-clock pacing (5x faster than real time), so the barge-in lands while the LLM is still streaming.
    res = await run_episode(ep, c, pace=0.2)
    assert res["interrupts"] == 1 and res["audio_after_interrupt"] == 0
    assert res["barge_in"][0]["was_generating"] and llm.closed_early == 1
    assert res["turns"][0]["status"] == "interrupted" and res["turns"][-1]["status"] == "done"


async def test_stage_milestones_are_ordered_and_relative_to_end_of_speech():
    res = await run_episode(episode(Step(tone(800), 1500)), components(FixedEndpointer(400)), pace=0)
    m = res["turns"][0]["marks_ms"]
    assert m["endpoint"] == 416  # virtual clock: 400 ms rounded up to 13 frames, models take no time
    assert m["endpoint"] <= m["asr"] <= m["llm_first_token"] <= m["tts_first_audio"]


async def test_llm_failure_ends_the_turn_with_an_error_instead_of_hanging():
    class Broken:
        last_source = "x"

        async def stream(self, messages):
            raise RuntimeError("provider down")
            yield  # pragma: no cover

    res = await run_episode(episode(Step(tone(800), 1500)), components(FixedEndpointer(400), llm=Broken()), pace=0)
    assert res["turns"][0]["status"].startswith("error: RuntimeError")


async def test_asr_starts_at_end_of_speech_and_runs_once_per_turn_for_every_endpointer():
    from conftest import FakeASR
    from turnline.agent import ScoredEndpointer

    seen = []
    reads_text = ScoredEndpointer(
        "text", lambda audio, probs, lang, tr: seen.append(tr.text) or 0.9, 0.8, 0.5, 600, 1200, needs_text=True
    )
    for endpointer in (FixedEndpointer(700), reads_text):
        asr = FakeASR("book a table")
        c = components(endpointer, asr=asr)
        res = await run_episode(episode(Step(tone(800), 1500)), c, pace=0)
        assert res["turns"][0]["status"] == "done" and asr.calls == 1  # the text model reused the speculative run
    assert seen == ["book a table"]


async def test_speculative_transcript_is_dropped_when_the_speaker_resumes():
    from conftest import FakeASR

    asr = FakeASR()
    c = components(FixedEndpointer(700), asr=asr)
    res = await run_episode(episode(Step(tone(600), 400), Step(tone(600), 1500)), c, pace=0)
    assert res["events"].count("resume") == 1 and res["events"].count("turn_end") == 1
    assert asr.calls == 2  # one run abandoned at the resume, one for the finished turn


async def test_barge_in_does_not_wait_for_a_slow_asr_run():
    import time as _time

    from conftest import FakeASR

    class SlowASR(FakeASR):
        def __call__(self, audio, language="en"):
            _time.sleep(0.5)
            return super().__call__(audio, language)

    # 320 ms of silence ends the turn early; the speaker resumes while its ASR is still running.
    c = components(FixedEndpointer(300), asr=SlowASR())
    res = await run_episode(episode(Step(tone(600), 500), Step(tone(600), 800), expected=2, tail=1000), c, pace=0.2)
    assert res["barge_in"] and res["barge_in"][0]["detect_to_cancel_ms"] < 100


async def test_asr_failure_under_a_transcript_model_reports_an_error_and_the_session_recovers():
    from conftest import FakeASR
    from turnline.agent import ScoredEndpointer, Session
    from turnline.replay import Recorder

    class FlakyASR(FakeASR):
        def __call__(self, audio, language="en"):
            if self.calls == 0:
                self.calls += 1
                raise RuntimeError("asr down")
            return super().__call__(audio, language)

    reads_text = ScoredEndpointer("text", lambda audio, probs, lang, tr: 0.9, 0.8, 0.5, 600, 1200, needs_text=True)
    c = components(reads_text, asr=FlakyASR())
    res = await run_episode(episode(Step(tone(800), 1500), Step(tone(800), 1500), expected=1), c, pace=0)
    assert res["events"].count("turn_error") == 1 and res["events"].count("turn_end") == 1
    assert res["turns"] == [{"turn": 1, "status": "done", "marks_ms": res["turns"][0]["marks_ms"]}]

    # The client is told: an error message, then the second utterance is answered as turn 1.
    rec = Recorder()
    s = Session(components(reads_text, asr=FlakyASR()), rec)
    for x in (tone(800), silence(1500), tone(800), silence(1500)):
        for i in range(0, len(x), 512):
            await s.feed((np.clip(x[i : i + 512], -1, 1) * 32767).astype("<i2").tobytes())
            for task in (s.decision_task, s.asr_task, s.response_task):
                if task is not None and not task.done():
                    await asyncio.wait([task])
    types = [m["type"] for _, m in rec.messages]
    assert types[0] == "error" and "asr down" in rec.messages[0][1]["message"]
    assert "turn_end" in types and "metrics" in types
    await s.close()


async def test_turn_keeps_the_vad_probabilities_of_its_onset_frames():
    """The pre-roll's speech frames keep their real VAD probabilities, so the live turn's speech
    regions start where the offline features (VAD over the whole clip) say speech started."""
    from turnline.agent import ScoredEndpointer
    from turnline.vad import speech_regions

    seen = []
    ep = ScoredEndpointer("probe", lambda audio, probs, lang, tr: seen.append((len(audio), probs)) or 0.9, 0.8, 0.5, 600, 1200)
    await run_episode(episode(Step(silence(480), 0), Step(tone(800), 1500)), components(ep), pace=0)
    n_audio, probs = seen[0]
    assert n_audio == len(probs) * 512
    # 10 pre-roll frames: 7 of silence, then the 3 speech frames that triggered speech_start.
    assert speech_regions(probs)[0] == (7, 7 + 25)
