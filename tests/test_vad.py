import numpy as np
import pytest

from turnline.vad import FRAME_MS, VADStateMachine, speech_regions


def run(sm, probs):
    return [(i, ev) for i, p in enumerate(probs) if (ev := sm.push(p))]


def test_speech_starts_after_consecutive_frames_and_reports_onset():
    sm = VADStateMachine(start_frames=3)
    events = run(sm, [0.9, 0.1, 0.9, 0.9, 0.9, 0.9])
    assert len(events) == 1
    i, ev = events[0]
    assert ev.kind == "speech_start" and i == 4 and ev.speech_frame == 2


def test_hangover_is_rounded_up_to_whole_frames_and_end_reports_last_speech_frame():
    sm = VADStateMachine(hangover_ms=200)
    assert sm.hangover_frames == 7  # 200 ms / 32 ms -> 7 frames = 224 ms
    probs = [0.9] * 5 + [0.0] * 6
    assert [e.kind for _, e in run(sm, probs)] == ["speech_start"]  # 6 silent frames: not yet
    ev = sm.push(0.0)
    assert ev.kind == "speech_end" and ev.speech_frame == 4 and ev.frame == 11
    assert sm.silence_ms == pytest.approx(7 * FRAME_MS)


def test_dip_between_off_and_on_does_not_end_speech():
    sm = VADStateMachine(on=0.5, off=0.35)
    probs = [0.9] * 4 + [0.4] * 20 + [0.9]
    assert [e.kind for _, e in run(sm, probs)] == ["speech_start"]


def test_off_above_on_is_rejected():
    with pytest.raises(ValueError):
        VADStateMachine(on=0.4, off=0.6)


def test_speech_regions_splits_on_silence_and_merges_short_gaps():
    probs = np.array([0, 0.9, 0.9, 0.1, 0.9, 0.9, 0, 0, 0, 0.9])
    assert speech_regions(probs) == [(1, 3), (4, 6), (9, 10)]
    assert speech_regions(probs, min_gap_frames=2) == [(1, 6), (9, 10)]
    assert FRAME_MS == 32
