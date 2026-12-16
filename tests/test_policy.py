import numpy as np
import pytest

from turnline.endpoint.bench import bootstrap, select
from turnline.endpoint.policy import Fixed, PausePool, Scored, evaluate, quantise, summarise


def test_quantise_rounds_up_to_vad_frames():
    assert quantise(700) == 704 and quantise(704) == 704 and quantise(200) == 224


def test_pause_survival_is_strictly_greater_than():
    pool = PausePool([300, 500, 500, 900])
    assert pool.survival(500) == pytest.approx(0.25)
    assert pool.survival(299) == 1.0 and pool.survival(900) == 0.0


def arrays(n, score, asr=100.0, model=10.0):
    return {"asr_ms": np.full(n, asr), "score": np.asarray(score, float), "model_ms": np.full(n, model)}


def test_fixed_timer_overlaps_speculative_asr_and_fir_is_pool_survival():
    pool = PausePool([250, 400, 800, 1200])
    r = evaluate(Fixed(700), arrays(3, [0, 0, 0]), arrays(5, [0] * 5), pool)
    assert np.allclose(r["latency"], 704) and np.allclose(r["decision"], 704)  # ASR (224 + 100) finished during the wait
    slow = evaluate(Fixed(700), arrays(3, [0, 0, 0], asr=900), arrays(5, [0] * 5), pool)
    assert np.allclose(slow["latency"], 224 + 900) and np.allclose(slow["decision"], 704)
    assert summarise(**r)["fir"] == pytest.approx(0.5)  # pauses of 800 and 1200 outlast 704 ms


def test_scored_tiers_and_who_waits_for_asr():
    pol = Scored("m", hi=0.8, lo=0.5, mid_ms=600, fallback_ms=1200, needs_asr=True)
    t = pol.decide(3, **arrays(3, [0.9, 0.6, 0.1], asr=300, model=5))
    assert t.nominal.tolist() == [224, 608, 1216]
    assert t.decided.tolist() == [224 + 300, 608, 1216]  # the text model waits for its transcript
    assert t.ready.tolist() == [524, 608, 1216]
    r = summarise(**evaluate(pol, arrays(3, [0.9, 0.6, 0.1], asr=300, model=5), arrays(1, [0.0]), PausePool([500])))
    assert r["first_check_share"] == pytest.approx(1 / 3) and r["decision_mean_ms"] == pytest.approx((524 + 608 + 1216) / 3)
    assert r["nominal_shares"] == pytest.approx({"224": 1 / 3, "608": 1 / 3, "1216": 1 / 3})
    audio_only = Scored("st", 0.8, 0.5, 600, 1200, needs_asr=False)
    t = audio_only.decide(3, **arrays(3, [0.9, 0.6, 0.1], asr=300, model=5))
    assert t.decided.tolist() == [229, 608, 1216]  # decides on audio alone ...
    assert t.ready.tolist() == [524, 608, 1216]  # ... but the LLM still needs the transcript


def test_slow_model_pays_in_latency_but_earns_no_cutoff_credit():
    pol = Scored("m", hi=0.8, lo=0.5, mid_ms=400, fallback_ms=800, needs_asr=True)
    t = pol.decide(2, **arrays(2, [0.6, 0.9], asr=900, model=0))
    assert t.decided.tolist() == [224 + 900, 224 + 900]  # the mid tier says 416 ms, but ASR finishes later
    pool = PausePool([300, 500, 1000])
    fir = summarise(**evaluate(pol, arrays(1, [1.0]), arrays(2, [0.6, 0.9], asr=900, model=0), pool))["fir"]
    assert fir == pytest.approx((2 / 3 + 1.0) / 2)  # judged at 416 and 224 ms, not at 1124 ms


def test_expected_fir_matches_random_pairing():
    rng = np.random.default_rng(0)
    pool = PausePool(rng.gamma(2.0, 250.0, 4000) + 200)
    pol = Scored("m", 0.7, 0.4, 600, 1000, needs_asr=False)
    inc = arrays(2000, rng.uniform(size=2000), model=3)
    exact = summarise(**evaluate(pol, arrays(1, [1.0]), inc, pool))["fir"]
    sampled = np.mean(rng.choice(pool.p, size=2000) > pol.decide(2000, **inc).nominal)
    assert exact == pytest.approx(sampled, abs=0.03)


def test_longer_fixed_thresholds_trade_latency_for_fewer_cutoffs():
    pool = PausePool(np.linspace(200, 2000, 100))
    res = [summarise(**evaluate(Fixed(t), arrays(10, [0] * 10), arrays(10, [0] * 10), pool)) for t in (300, 700, 1500)]
    assert [r["fir"] for r in res] == sorted([r["fir"] for r in res], reverse=True)
    assert [r["p50_ms"] for r in res] == sorted(r["p50_ms"] for r in res)
    assert [r["decision_p50_ms"] for r in res] == [320, 704, 1504]


def test_select_picks_fastest_policy_within_the_fir_target():
    a, b, c = object(), object(), object()
    scored = [
        (a, {"fir": 0.02, "p50_ms": 900, "p95_ms": 1000}),
        (b, {"fir": 0.04, "p50_ms": 500, "p95_ms": 900}),
        (c, {"fir": 0.10, "p50_ms": 300, "p95_ms": 400}),
    ]
    assert select(scored, 0.05)[0] is b
    assert select(scored, 0.01) is None
    tied = [
        (a, {"fir": 0.0, "p50_ms": 900, "p95_ms": 1000, "decision_p50_ms": 800, "decision_p95_ms": 800}),
        (b, {"fir": 0.0, "p50_ms": 900, "p95_ms": 1000, "decision_p50_ms": 224, "decision_p95_ms": 800}),
    ]
    assert select(tied, 0.05)[0] is b  # same ready time (ASR-bound): the quicker decision wins


def test_select_breaks_an_asr_bound_tie_by_the_policys_own_timer():
    """A transcript model whose every decision waits for slow ASR ties on ready and decision latency
    for every setting; the most eager setting within the target must win, not the first in the grid."""
    pool = PausePool(np.linspace(200, 1500, 60))
    comp = arrays(50, np.linspace(0, 1, 50), asr=2000, model=1)
    inc = arrays(50, np.linspace(0, 0.9, 50), asr=2000, model=1)
    grid = [Scored("m", hi, hi, 400, fb, needs_asr=True) for hi in (0.99, 0.8) for fb in (1500, 800)]
    scored = [(p, summarise(**evaluate(p, comp, inc, pool))) for p in grid]
    assert len({(r["p50_ms"], r["p95_ms"], r["decision_p50_ms"], r["decision_p95_ms"]) for _, r in scored}) == 1
    target = summarise(**evaluate(Fixed(700), comp, inc, pool))["fir"]
    pol, res = select(scored, target)
    assert (pol.hi, pol.fallback_ms) == (0.8, 800) and res["fir"] <= target
    assert res["nominal_mean_ms"] == min(r["nominal_mean_ms"] for _, r in scored if r["fir"] <= target)


def test_bootstrap_is_paired_and_seeded():
    pool = PausePool(np.linspace(200, 1500, 50))
    comp = {k: arrays(40, np.linspace(0, 1, 40)) for k in ("f", "g")}
    inc = {k: arrays(30, np.linspace(0, 1, 30)) for k in ("f", "g")}
    pols = {"f": Fixed(700), "g": Fixed(700)}
    b1 = bootstrap(pols, comp, inc, pool, 50, seed=1)
    b2 = bootstrap(pols, comp, inc, pool, 50, seed=1)
    assert np.array_equal(b1["f"]["fir"], b2["f"]["fir"])
    assert np.array_equal(b1["f"]["p50"], b1["g"]["p50"])  # identical policies, shared resamples: zero difference
