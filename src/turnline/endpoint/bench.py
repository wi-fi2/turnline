"""The endpointing benchmark: latency against false-interruption rate on held-out Smart Turn clips.

Method (README "Method" has the prose version):
1. Pause pools. Mid-turn pauses are the silent gaps (>= 200 ms) between VAD speech regions inside
   human-recorded English clips: places where a speaker paused and then went on. Validation uses
   pauses from train-shard clips, test uses pauses from test clips.
2. Each policy is scored on finished turns (latency) and unfinished turns (FIR); see policy.py.
3. For every fixed threshold T, each model's policy parameters are picked on validation as the
   setting with the lowest median ready latency whose validation FIR is no higher than fixed-T's.
   Ties are broken by ready p95, then decision p50 / p95, then the policy's nominal timer on
   finished turns (p50, p95, mean). When ASR is slower than every timer, ready latency is the same
   for every setting, so the rule is in effect a decision-latency rule; for a model that waits for
   the transcript, decision latency ties too, and the nominal timer decides: the most eager setting
   that stays within the FIR target. The picked setting is then run once on test.
4. 95% intervals by bootstrap (finished clips, unfinished clips and the pause pool resampled
   together), and paired: the same resample is used for both policies of a comparison.
"""

from __future__ import annotations

import itertools
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

from ..stats import auc, ci
from ..vad import FRAME, SR
from . import model as M
from .dataset import CHECK_MS, load_rows
from .policy import Fixed, PausePool, Scored, evaluate, summarise

FIXED_MS = [300, 400, 500, 600, 700, 800, 1000, 1200, 1500]
HEADLINE_FIXED_MS = 700  # chosen before any test result was seen
MID_MS = [400, 600, 800]
FALLBACK_MS = [800, 1000, 1200, 1500, 2000]
# bootstrap statistic -> (result field, its interval field)
BOOT_FIELDS = {
    "p50": ("p50_ms", "p50_ci"),
    "p95": ("p95_ms", "p95_ci"),
    "dec_p50": ("decision_p50_ms", "decision_p50_ci"),
    "dec_p95": ("decision_p95_ms", "decision_p95_ci"),
    "fir": ("fir", "fir_ci"),
}


RSS_PER_MB = 1 << 20 if sys.platform == "darwin" else 1 << 10  # ru_maxrss is bytes on macOS, KiB on Linux


def zero_padded(r: dict) -> bool:
    """True when the recording stops less than CHECK_MS after the last speech frame, so the turn
    audio the endpointer sees was zero-padded (dataset.turn_audio)."""
    return r["n_samples"] < r["regions"][-1][1] * FRAME + int(CHECK_MS * SR / 1000)


def pause_pool(rows: list[dict]) -> PausePool:
    return PausePool([p for r in rows if r["language"] == "eng" and not r["synthetic"] for p in r["pauses_ms"]])


def arrays(rows: list[dict], score: np.ndarray, model_ms: np.ndarray) -> tuple[dict, dict]:
    y = np.array([r["complete"] for r in rows])
    asr_ms = np.array([r["asr_s"] * 1000 for r in rows])

    def pick(mask):
        return {"asr_ms": asr_ms[mask], "score": score[mask], "model_ms": model_ms[mask]}

    return pick(y), pick(~y)


def grid(label: str, scores: np.ndarray, needs_asr: bool) -> list[Scored]:
    qs = np.unique(np.round(np.quantile(scores, np.linspace(0.2, 0.98, 27)), 4))
    out = []
    for hi, lo in itertools.combinations_with_replacement(sorted(qs, reverse=True), 2):
        for mid, fb in itertools.product(MID_MS, FALLBACK_MS):
            if hi == lo and mid != MID_MS[0]:
                continue  # mid is unused when the middle tier is empty
            if mid < fb:
                out.append(Scored(label, float(hi), float(lo), mid, fb, needs_asr))
    return out


def frontier(policies, comp: dict, inc: dict, pool: PausePool) -> list[tuple]:
    """Validation results for every policy in a grid, computed once and reused for every target."""
    return [(p, summarise(**evaluate(p, comp, inc, pool))) for p in policies]


SELECT_KEYS = ("p50_ms", "p95_ms", "decision_p50_ms", "decision_p95_ms", "nominal_p50_ms", "nominal_p95_ms", "nominal_mean_ms")


def select(scored: list[tuple], max_fir: float):
    """Among policies within the FIR target, the lowest by SELECT_KEYS in order (see the module doc)."""
    ok = [(p, r) for p, r in scored if r["fir"] <= max_fir + 1e-12]
    return min(ok, key=lambda pr: tuple(pr[1].get(k, 0.0) for k in SELECT_KEYS)) if ok else None


def bootstrap(policies: dict, comp: dict, inc: dict, pool: PausePool, b: int, seed: int) -> dict:
    """Bootstrap distributions of ready p50/p95, decision p50/p95 and FIR for several policies. Every
    policy sees the same resample, so differences between them are paired."""
    rng = np.random.default_rng(seed)
    done = {n: p.decide(len(comp[n]["asr_ms"]), **comp[n]) for n, p in policies.items()}
    nominal = {n: p.decide(len(inc[n]["asr_ms"]), **inc[n]).nominal for n, p in policies.items()}
    n_c = len(next(iter(done.values())).ready)
    n_i = len(next(iter(nominal.values())))
    out = {n: {k: np.empty(b) for k in ("p50", "p95", "dec_p50", "dec_p95", "fir")} for n in policies}
    for k in range(b):
        ic, ii = rng.integers(0, n_c, n_c), rng.integers(0, n_i, n_i)
        boot_pool = PausePool(pool.p[rng.integers(0, len(pool.p), len(pool.p))])
        for n in policies:
            o = out[n]
            o["p50"][k], o["p95"][k] = np.percentile(done[n].ready[ic], [50, 95])
            o["dec_p50"][k], o["dec_p95"][k] = np.percentile(done[n].decided[ic], [50, 95])
            o["fir"][k] = boot_pool.survival(nominal[n][ii]).mean()
    return out


def run(root: Path, feats: Path, out: Path, b: int = 1000, seed: int = 0, model_dir: Path | None = None) -> dict:
    t_start = time.time()
    rows = load_rows(root, feats)
    eng_asr = [r for r in rows if r["language"] == "eng" and r["transcript"] is not None]
    train = [r for r in eng_asr if r["split"] == "train"]
    val = [r for r in eng_asr if r["split"] == "val"]
    test = [r for r in eng_asr if r["split"] == "test"]
    pool_val = pause_pool([r for r in rows if r["split"] in ("train", "val")])
    pool_test = pause_pool([r for r in rows if r["split"] == "test"])

    models = {fs: M.train(train, fs, seed) for fs in ("all", "acoustic", "text")}

    per_call_ms: dict[str, float] = {}

    def gbm_ms(m: M.Endpointer, rs: list[dict], key: str) -> np.ndarray:
        """Features + model time per clip: the measured acoustic-feature time plus one timed call
        (the mean of up to 200 single-row calls, timed in this run and recorded in the result)."""
        x = M.matrix(rs[:200], m.names)
        t0 = time.perf_counter()
        for i in range(len(x)):
            m.score(x[i : i + 1])
        per_call_ms[key] = (time.perf_counter() - t0) / len(x) * 1000
        return np.array([r["acoustic_s"] * 1000 + per_call_ms[key] for r in rs])

    def arms(rs, split):
        """score, model time (ms), needs_asr for every endpointer on a set of rows."""
        d = {}
        for fs in ("all", "acoustic"):
            m = models[fs]
            d[f"learned-{fs}"] = (m.score(M.matrix(rs, m.names)), gbm_ms(m, rs, f"learned-{fs}/{split}"), m.needs_text)
        d["smart-turn"] = (np.array([r["smart_turn"] for r in rs]), np.array([r["smart_turn_s"] * 1000 for r in rs]), False)
        return d

    arms_val, arms_test = arms(val, "val"), arms(test, "test")
    fixed = {f"fixed-{t}ms": Fixed(t) for t in FIXED_MS}

    def data(rs, arm_d):
        comp, inc = {}, {}
        dummy = np.zeros(len(rs))
        for name in fixed:
            comp[name], inc[name] = arrays(rs, dummy, dummy)
        for name, (score, ms, _) in arm_d.items():
            comp[name], inc[name] = arrays(rs, score, ms)
        return comp, inc

    comp_val, inc_val = data(val, arms_val)
    comp_test, inc_test = data(test, arms_test)

    grids = {
        name: frontier(grid(name, score, needs_asr), comp_val[name], inc_val[name], pool_val)
        for name, (score, _, needs_asr) in arms_val.items()
    }
    matched = []
    for t in FIXED_MS:
        fname = f"fixed-{t}ms"
        target = summarise(**evaluate(fixed[fname], comp_val[fname], inc_val[fname], pool_val))["fir"]
        row = {"fixed_ms": t, "val_fir_target": target, "picked": {}}
        policies = {fname: fixed[fname]}
        for name in arms_val:
            picked = select(grids[name], target)
            if picked is None:
                row["picked"][name] = None
                continue
            pol, val_res = picked
            row["picked"][name] = {
                "policy": pol.name,
                "hi": pol.hi,
                "lo": pol.lo,
                "mid_ms": pol.mid_ms,
                "fallback_ms": pol.fallback_ms,
                "val": val_res,
            }
            policies[name] = pol
        boots = bootstrap(policies, comp_test, inc_test, pool_test, b, seed + t)
        row["test"] = {}
        for name, pol in policies.items():
            res = summarise(**evaluate(pol, comp_test[name], inc_test[name], pool_test))
            bt = boots[name]
            res.update({ci_key: ci(bt[k]) for k, (_, ci_key) in BOOT_FIELDS.items()})
            if name != fname:
                base, ref = boots[fname], row["test"][fname]
                res["diff_vs_fixed"] = {f: res[f] - ref[f] for f, _ in BOOT_FIELDS.values()} | {
                    ci_key: ci(bt[k] - base[k]) for k, (_, ci_key) in BOOT_FIELDS.items()
                }
            row["test"][name] = res
        matched.append(row)

    # Classification quality, threshold-free, on every test clip a model can score.
    cls = {}
    ys = np.array([r["complete"] for r in test])
    groups = {
        "eng-all": np.ones(len(test), bool),
        "eng-human": np.array([not r["synthetic"] for r in test]),
        "eng-synthetic": np.array([r["synthetic"] for r in test]),
    }
    text_model = models["text"]
    scores_test = {**{k: v[0] for k, v in arms_test.items()}, "learned-text": text_model.score(M.matrix(test, text_model.names))}
    for name, s in scores_test.items():
        cls[name] = {
            g: {"n": int(m.sum()), "auc": auc(ys[m], s[m]), "acc@0.5": float(((s[m] >= 0.5) == ys[m]).mean())}
            for g, m in groups.items()
        }

    # Sensitivity to zero-padding. Turn audio is cut 200 ms after the last speech frame and zero-padded
    # when the recording stops sooner; on human clips that happens more often for unfinished turns, so
    # digital silence at the end could carry label information. Re-score human clips without padding.
    human = [r for r in test if not r["synthetic"]]
    y_h = np.array([r["complete"] for r in human])
    pad_h = np.array([zero_padded(r) for r in human])
    hum_idx = np.array([not r["synthetic"] for r in test])
    eng_human_rows = [r for r in rows if r["language"] == "eng" and not r["synthetic"]]
    padding = {
        "padded_share_human_test": {
            "complete": float(pad_h[y_h].mean()),
            "incomplete": float(pad_h[~y_h].mean()),
            "n_complete": int(y_h.sum()),
            "n_incomplete": int((~y_h).sum()),
        },
        "padded_share_human_all_splits": {
            str(lab): float(np.mean([zero_padded(r) for r in eng_human_rows if r["complete"] == lab])) for lab in (True, False)
        },
        # How well trailing silence alone separates the labels (no model): over the whole recording, and
        # within the 200 ms after the last speech frame that the endpointer sees (where the zeros are).
        "trailing_ms_auc_human_test": auc(y_h, np.array([r["trailing_ms"] for r in human])),
        "visible_trailing_ms_auc_human_test": auc(y_h, np.minimum([r["trailing_ms"] for r in human], CHECK_MS)),
        "auc_human_test": {
            name: {
                "all": auc(y_h, s[hum_idx]),
                "unpadded": auc(y_h[~pad_h], s[hum_idx][~pad_h]),
                "n_all": int(len(y_h)),
                "n_unpadded": int((~pad_h).sum()),
            }
            for name, s in scores_test.items()
        },
    }

    # Hindi: no usable transcripts, so an acoustic model trained on every train clip vs Smart Turn.
    all_train = [r for r in rows if r["split"] == "train"]
    hin_test = [r for r in rows if r["language"] == "hin" and r["split"] == "test"]
    hindi = {}
    if hin_test:
        ac_all = M.train(all_train, "acoustic", seed)
        yh = np.array([r["complete"] for r in hin_test])
        for name, s in {
            "learned-acoustic(eng+hin)": ac_all.score(M.matrix(hin_test, ac_all.names)),
            "smart-turn": np.array([r["smart_turn"] for r in hin_test]),
        }.items():
            hindi[name] = {"n": len(hin_test), "auc": auc(yh, s), "acc@0.5": float(((s >= 0.5) == yh).mean())}

    importances = {}
    try:
        from sklearn.inspection import permutation_importance

        m = models["all"]
        xv = M.matrix(val, m.names)
        yv = np.array([r["complete"] for r in val])
        pi = permutation_importance(m.clf, xv, yv, scoring="roc_auc", n_repeats=5, random_state=seed)
        importances = dict(sorted(((n, float(v)) for n, v in zip(m.names, pi.importances_mean)), key=lambda kv: -kv[1])[:12])
    except Exception as e:  # importance is a diagnostic; its failure must not sink the benchmark
        importances = {"error": str(e)}

    def q(a):
        return {k: float(v) for k, v in zip(("p10", "p25", "p50", "p75", "p90", "p95"), np.percentile(a, [10, 25, 50, 75, 90, 95]))}

    result = {
        "data": {
            "n_train": len(train),
            "n_val": len(val),
            "n_test": len(test),
            "test_complete": int(sum(r["complete"] for r in test)),
            "test_incomplete": int(sum(not r["complete"] for r in test)),
            "test_synthetic_share": float(np.mean([r["synthetic"] for r in test])),
            "pause_pool_val": {"n": len(pool_val.p), **q(pool_val.p)},
            "pause_pool_test": {"n": len(pool_test.p), **q(pool_test.p)},
            "asr_ms_test": q([r["asr_s"] * 1000 for r in test]),
            "smart_turn_ms_test": q([r["smart_turn_s"] * 1000 for r in test]),
            "acoustic_feature_ms_test": q([r["acoustic_s"] * 1000 for r in test]),
            # 1-minute load average sampled after each test clip in each feature pass: the acoustic pass
            # (prosody + Smart Turn timings) and the ASR pass (Whisper timings) ran at different times.
            "load_avg_acoustic_pass_test": q([r["load"] for r in test if r.get("load") is not None])
            if any(r.get("load") is not None for r in test)
            else None,
            "load_avg_asr_pass_test": q([r["asr_load"] for r in test if r.get("asr_load") is not None])
            if any(r.get("asr_load") is not None for r in test)
            else None,
            "trailing_ms_synthetic_eng": q([r["trailing_ms"] for r in rows if r["language"] == "eng" and r["synthetic"]]),
            "trailing_ms_human_by_label": {
                str(lab): q([r["trailing_ms"] for r in rows if r["language"] == "eng" and not r["synthetic"] and r["complete"] == lab])
                for lab in (True, False)
            },
        },
        "models": {k: m.meta for k, m in models.items()},
        "headline_fixed_ms": HEADLINE_FIXED_MS,
        "matched": matched,
        "classification_test": cls,
        "hindi_test": hindi,
        "zero_padding_sensitivity": padding,
        "permutation_importance_val_auc": importances,
        "bootstrap": {"resamples": b, "seed": seed},
        "selection_keys": list(SELECT_KEYS),
        "gbm_call_ms": per_call_ms,
        "runtime_s": round(time.time() - t_start, 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / RSS_PER_MB, 1),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, default=float))

    if model_dir is not None:
        head = next(r for r in matched if r["fixed_ms"] == HEADLINE_FIXED_MS)
        model_dir.mkdir(parents=True, exist_ok=True)
        models["all"].save(model_dir / "endpointer.pkl")
        import sklearn

        for name, fname in (("learned-all", "endpointer.json"), ("smart-turn", "smart_turn.json")):
            p = head["picked"].get(name)
            if p:
                cfg = {k: p[k] for k in ("hi", "lo", "mid_ms", "fallback_ms")} | {"matched_to": f"fixed-{HEADLINE_FIXED_MS}ms"}
                if name == "learned-all":
                    cfg["sklearn_version"] = sklearn.__version__  # endpointer.pkl only loads reliably in this version
                (model_dir / fname).write_text(json.dumps(cfg, indent=1))
    return result
