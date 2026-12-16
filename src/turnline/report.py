"""Markdown tables from the result JSON files, so README numbers are generated, not typed."""

from __future__ import annotations


def _ms(x: float) -> str:
    return f"{x:.0f}"


def _iv(v: list[float], pct: bool = False) -> str:
    return f"[{v[0] * 100:.1f}, {v[1] * 100:.1f}]" if pct else f"[{v[0]:.0f}, {v[1]:.0f}]"


def endpointing_table(res: dict, names=("learned-all", "learned-acoustic", "smart-turn")) -> str:
    """decision = end of speech to turn declared over; ready = turn over and transcript in hand."""
    lines = [
        "| matched to | policy | FIR % [95% CI] | decision p50 / p95 ms | Δ decision p50 [CI] | ready p50 / p95 ms "
        "| Δ ready p50 [CI] | Δ ready p95 [CI] |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in res["matched"]:
        fname = f"fixed-{row['fixed_ms']}ms"
        star = " (headline)" if row["fixed_ms"] == res.get("headline_fixed_ms") else ""
        f = row["test"][fname]
        lines.append(
            f"| **{fname}**{star} | fixed | {f['fir'] * 100:.1f} {_iv(f['fir_ci'], True)} | "
            f"{_ms(f['decision_p50_ms'])} / {_ms(f['decision_p95_ms'])} | | {_ms(f['p50_ms'])} / {_ms(f['p95_ms'])} | | |"
        )
        for n in names:
            t = row["test"].get(n)
            if t is None:
                lines.append(f"| | {n} | no setting met the target on validation | | | | | |")
                continue
            d = t["diff_vs_fixed"]
            lines.append(
                f"| | {n} | {t['fir'] * 100:.1f} {_iv(t['fir_ci'], True)} | "
                f"{_ms(t['decision_p50_ms'])} / {_ms(t['decision_p95_ms'])} | "
                f"{d['decision_p50_ms']:+.0f} {_iv(d['decision_p50_ci'])} | {_ms(t['p50_ms'])} / {_ms(t['p95_ms'])} | "
                f"{d['p50_ms']:+.0f} {_iv(d['p50_ci'])} | {d['p95_ms']:+.0f} {_iv(d['p95_ci'])} |"
            )
    return "\n".join(lines)


def classification_table(res: dict) -> str:
    groups = ("eng-all", "eng-human", "eng-synthetic")
    lines = ["| model | " + " | ".join(f"{g} AUC / acc@0.5" for g in groups) + " |", "|---|" + "---|" * len(groups)]
    for name, by in res["classification_test"].items():
        cells = [f"{by[g]['auc']:.3f} / {by[g]['acc@0.5'] * 100:.1f}%" for g in groups]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    n = res["classification_test"][next(iter(res["classification_test"]))]
    lines.append("| n clips | " + " | ".join(str(n[g]["n"]) for g in groups) + " |")
    return "\n".join(lines)


def replay_table(results: list[dict]) -> str:
    """End-to-end replays: ms from end of speech to each milestone, first turn of each episode."""
    keys = ("endpoint", "asr", "llm_first_token", "tts_first_audio")
    lines = [
        "| endpointer | episodes | cut off early | first turns answered | "
        + " | ".join(f"{k} p50 / p95" for k in keys)
        + " | load avg (median) |",
        "|---|---|---|---|" + "---|" * len(keys) + "---|",
    ]
    for r in results:
        s = r["summary"]
        m = s["first_turn_marks_ms"]
        cells = [f"{m[k]['p50']:.0f} / {m[k]['p95']:.0f}" if k in m else "n/a" for k in keys]
        n = m.get("tts_first_audio", {}).get("n", 0)
        load = s.get("load_avg_1m", {}).get("median")
        load_cell = "n/a" if load is None else f"{load:.1f}"
        lines.append(
            f"| {s['policy']} | {s['episodes']} | {s['premature_episodes']} | {n} | " + " | ".join(cells) + f" | {load_cell} |"
        )
    return "\n".join(lines)


def barge_in_table(res: dict) -> str:
    s = res["summary"]
    lines = ["| fixture | episodes | interrupted | audio sent after interrupt |", "|---|---|---|---|"]
    for kind in ("speech", "speech_snr5", "noise_white", "noise_pink", "noise_clicks"):
        if kind in s:
            k = s[kind]
            lines.append(f"| {kind} | {k['episodes']} | {k['interrupted']} | {k['audio_after_interrupt']} |")
    t = [
        f"{key}: p50 {s[key]['p50']:.1f}, p95 {s[key]['p95']:.1f}, max {s[key]['max']:.1f} (n={s[key]['n']})"
        for key in ("onset_to_detect_ms", "detect_to_cancel_ms", "onset_to_cancel_ms")
        if key in s
    ]
    return "\n".join(lines) + "\n\n" + "\n".join(f"- {x}" for x in t)
