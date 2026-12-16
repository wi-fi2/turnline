import numpy as np
import pytest

from turnline.bench_live import normalise
from turnline.stats import auc, ci, wer


def test_wer_counts_substitutions_insertions_and_deletions():
    assert wer("a b c d".split(), "a x c".split()) == (2, 4)
    assert wer([], ["a"]) == (1, 0)


def test_normalise_spells_digits_and_drops_hesitations_on_both_sides():
    ref = normalise("AND I'M PARTICIPANT C NINE P TWO UH")
    hyp = normalise("And, um, I'm participant C9P2.")
    assert ref == hyp == ["and", "i'm", "participant", "c", "nine", "p", "two"]
    assert normalise("It costs 1,250 rupees") == ["it", "costs", "one", "thousand", "two", "hundred", "fifty", "rupees"]


def test_auc_matches_pairwise_definition_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200).astype(bool)
    s = np.round(rng.normal(y * 0.8, 1.0), 1)  # rounding creates ties
    pairs = [(a > b) + 0.5 * (a == b) for a in s[y] for b in s[~y]]
    assert auc(y, s) == pytest.approx(np.mean(pairs))


def test_ci_is_the_central_interval():
    assert ci(np.arange(1001)) == pytest.approx([25, 975])


def test_committed_wer_result_keeps_counts_but_no_edacc_text():
    import json
    from pathlib import Path

    from turnline.bench_live import summarise_wer

    res = json.loads((Path(__file__).parent.parent / "results" / "wer_edacc_base.json").read_text())
    assert all(set(u) == {"file", "edits", "words", "asr_s", "audio_s", "load"} for u in res["utterances"])
    s, ref = summarise_wer(res["utterances"]), res["summary"]
    assert (s["utterances"], s["words"], round(s["wer"], 4)) == (ref["utterances"], ref["words"], round(ref["wer"], 4))
