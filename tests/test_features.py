import json
from pathlib import Path

import numpy as np
import pytest

from turnline.endpoint import features as F
from turnline.endpoint.dataset import intra_pauses, turn_audio
from turnline.endpoint.smartturn import features as st_features
from turnline.endpoint.smartturn import last_seconds, mel_filters

SR = 16_000


def glide(f_start, f_end, seconds=1.0, amp=0.3):
    t = np.arange(int(SR * seconds)) / SR
    f = np.linspace(f_start, f_end, len(t))
    return (amp * np.sin(2 * np.pi * np.cumsum(f) / SR)).astype(np.float32)


def test_pitch_track_finds_the_fundamental():
    f0 = F.pitch_track(glide(150, 150))
    assert np.nanmedian(f0) == pytest.approx(150, rel=0.03)


def test_falling_and_rising_pitch_have_opposite_slopes():
    regions = [(0, int(1.5 * SR / 512))]
    fall = F.acoustic(glide(220, 120, 1.5), regions)
    rise = F.acoustic(glide(120, 220, 1.5), regions)
    assert fall["f0_slope_500"] < -2 and rise["f0_slope_500"] > 2  # semitones per second
    assert fall["f0_final_rel_st"] < 0 < rise["f0_final_rel_st"]


def test_fading_energy_has_negative_slope():
    x = glide(150, 150, 1.0) * np.linspace(1, 0.05, SR).astype(np.float32)
    ac = F.acoustic(x, [(0, SR // 512)])
    assert ac["energy_slope_300"] < 0 and ac["energy_final_rel_db"] < 0


def test_features_ignore_audio_after_the_last_speech_region():
    """Trailing silence differs between data sources; it must not reach the model."""
    x = glide(180, 140, 1.0)
    regions = [(0, SR // 512)]
    a = F.acoustic(x, regions)
    b = F.acoustic(np.concatenate([x, np.random.default_rng(0).normal(0, 0.2, SR).astype(np.float32)]), regions)
    assert a == b


def test_pause_features_count_only_pauses_of_200ms_or_more():
    regions = [(0, 10), (13, 20), (40, 50)]  # gaps of 3 frames (96 ms) and 20 frames (640 ms)
    ac = F.acoustic(np.zeros(60 * 512, np.float32) + 0.01, regions)
    assert ac["n_pauses"] == 1 and ac["max_pause_ms"] == pytest.approx(640)
    assert intra_pauses(regions) == [pytest.approx(640)]


def test_turn_audio_keeps_200ms_after_speech_and_pads_short_recordings():
    x = np.ones(30 * 512, np.float32)
    assert len(turn_audio(x, [(0, 10)])) == 10 * 512 + 3200
    assert len(turn_audio(x, [(0, 30)])) == 30 * 512 + 3200  # recording ends at speech end: zero padded


@pytest.mark.parametrize(
    "text,key",
    [
        ("I was going to say and", "last_continuer"),
        ("so, um", "last_filler"),
        ("Is it open today?", "ends_question"),
        ("I need a table for two.", "ends_terminal"),
        ("well, I think", "ends_no_punct"),
        ("let me see...", "ends_ellipsis"),
    ],
)
def test_text_cues(text, key):
    assert F.textual(text)[key] == 1.0


def test_terminal_and_ellipsis_are_exclusive_and_hindi_list_is_used():
    assert F.textual("let me see...")["ends_terminal"] == 0.0
    assert F.textual("मैं कल जाऊँगा और", "hin")["last_continuer"] == 1.0
    assert F.textual("", "eng")["n_words"] == 0.0
    assert len(F.vector(F.acoustic(glide(150, 150), [(0, 31)]), F.textual("hi."), "eng")) == len(F.NAMES)


def test_smart_turn_features_match_transformers_reference():
    ref = json.loads((Path(__file__).parent / "fixtures" / "whisper_mel_reference.json").read_text())
    t = np.arange(SR * 3) / SR
    a = (0.3 * np.sin(2 * np.pi * (200 + 300 * t) * t) * np.exp(-t)).astype(np.float32)
    mine = st_features(a)[0]
    assert mine.shape == (80, 800)
    assert np.abs(mine[:, -300::10] - np.array(ref["last_frames"])).max() < 1e-4
    assert mine.mean() == pytest.approx(ref["mean"], abs=1e-5)


def test_smart_turn_window_keeps_the_end_and_pads_the_start():
    x = np.arange(10, dtype=np.float32)
    assert last_seconds(x)[-10:].tolist() == x.tolist() and last_seconds(x)[0] == 0
    assert len(last_seconds(np.ones(9 * SR))) == 8 * SR
    assert mel_filters().shape == (201, 80)


def test_shipped_endpointer_loads_in_the_pinned_scikit_learn_and_scores_a_turn():
    from turnline.server import make_endpointer

    ep = make_endpointer("learned")  # what `turnline serve` loads, version check included
    assert ep.needs_text
    p = ep.score_fn(np.zeros(SR, np.float32), np.r_[np.ones(20), np.zeros(11)].astype(np.float32), "eng", None)
    assert 0.0 <= p <= 1.0


def test_a_model_pickled_by_another_scikit_learn_is_refused_with_a_clear_error():
    from turnline.endpoint.model import check_sklearn

    with pytest.raises(RuntimeError, match="pickled with scikit-learn 0.24.2"):
        check_sklearn("0.24.2")
    with pytest.raises(RuntimeError, match="no scikit-learn version recorded"):
        check_sklearn(None)
