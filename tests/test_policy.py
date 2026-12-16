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


def test_fixed_latency_adds_asr_after_the_timeout_and_fir_is_pool_survival():
    pool = PausePool([250, 400, 800, 1200])
    r = evaluate(Fixed(700), arrays(3, [0, 0, 0]), arrays(5, [0] * 5), pool)
    assert np.allclose(r["latency"], 704 + 100)
    assert summarise(**r)["fir"] == pytest.approx(0.5)  # pauses of 800 and 1200 outlast 704 ms


def test_scored_tiers_and_asr_on_the_critical_path():
    pol = Scored("m", hi=0.8, lo=0.5, mid_ms=600, fallback_ms=1200, needs_asr=True)
    nominal, ready = pol.decide(3, **arrays(3, [0.9, 0.6, 0.1], asr=300, model=5))
    assert nominal.tolist() == [224, 608, 1216]
    assert ready.tolist() == [224 + 5 + 300, 608, 1216]  # the transcript is already in hand
    audio_only = Scored("st", 0.8, 0.5, 600, 1200, needs_asr=False)
    nominal, ready = audio_only.decide(3, **arrays(3, [0.9, 0.6, 0.1], asr=300, model=5))
    assert nominal.tolist() == [224, 608, 1216] and ready.tolist() == [229 + 300, 908, 1516]


def test_slow_model_pays_in_latency_but_earns_no_cutoff_credit():
    pol = Scored("m", hi=0.8, lo=0.5, mid_ms=400, fallback_ms=800, needs_asr=True)
    nominal, ready = pol.decide(2, **arrays(2, [0.6, 0.9], asr=900, model=0))
    assert ready.tolist() == [224 + 900, 224 + 900]  # the mid tier says 416 ms, but ASR finishes later
    pool = PausePool([300, 500, 1000])
    fir = summarise(**evaluate(pol, arrays(1, [1.0]), arrays(2, [0.6, 0.9], asr=900, model=0), pool))["fir"]
    assert fir == pytest.approx((2 / 3 + 1.0) / 2)  # judged at 416 and 224 ms, not at 1124 ms


def test_expected_fir_matches_random_pairing():
    rng = np.random.default_rng(0)
    pool = PausePool(rng.gamma(2.0, 250.0, 4000) + 200)
    pol = Scored("m", 0.7, 0.4, 600, 1000, needs_asr=False)
    inc = arrays(2000, rng.uniform(size=2000), model=3)
    exact = summarise(**evaluate(pol, arrays(1, [1.0]), inc, pool))["fir"]
    decided, _ = pol.decide(2000, **inc)
    sampled = np.mean(rng.choice(pool.p, size=2000) > decided)
    assert exact == pytest.approx(sampled, abs=0.03)


def test_longer_fixed_thresholds_trade_latency_for_fewer_cutoffs():
    pool = PausePool(np.linspace(200, 2000, 100))
    res = [summarise(**evaluate(Fixed(t), arrays(10, [0] * 10), arrays(10, [0] * 10), pool)) for t in (300, 700, 1500)]
    assert [r["fir"] for r in res] == sorted([r["fir"] for r in res], reverse=True)
    assert [r["p50_ms"] for r in res] == sorted(r["p50_ms"] for r in res)


def test_select_picks_fastest_policy_within_the_fir_target():
    a, b, c = object(), object(), object()
    scored = [
        (a, {"fir": 0.02, "p50_ms": 900, "p95_ms": 1000}),
        (b, {"fir": 0.04, "p50_ms": 500, "p95_ms": 900}),
        (c, {"fir": 0.10, "p50_ms": 300, "p95_ms": 400}),
    ]
    assert select(scored, 0.05)[0] is b
    assert select(scored, 0.01) is None


def test_bootstrap_is_paired_and_seeded():
    pool = PausePool(np.linspace(200, 1500, 50))
    comp = {k: arrays(40, np.linspace(0, 1, 40)) for k in ("f", "g")}
    inc = {k: arrays(30, np.linspace(0, 1, 30)) for k in ("f", "g")}
    pols = {"f": Fixed(700), "g": Fixed(700)}
    b1 = bootstrap(pols, comp, inc, pool, 50, seed=1)
    b2 = bootstrap(pols, comp, inc, pool, 50, seed=1)
    assert np.array_equal(b1["f"]["fir"], b2["f"]["fir"])
    assert np.array_equal(b1["f"]["p50"], b1["g"]["p50"])  # identical policies, shared resamples: zero difference
