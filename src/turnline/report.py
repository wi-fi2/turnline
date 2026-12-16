"""Markdown tables from the result JSON files, so README numbers are generated, not typed."""

from __future__ import annotations


def _ms(x: float) -> str:
    return f"{x:.0f}"


def _iv(v: list[float], pct: bool = False) -> str:
    return f"[{v[0] * 100:.1f}, {v[1] * 100:.1f}]" if pct else f"[{v[0]:.0f}, {v[1]:.0f}]"


def _mean_first(t: dict) -> str:
    """Mean decision time, and the share of finished turns ended at the first check (models only)."""
    if "decision_mean_ms" not in t:
        return ""
    share = t.get("first_check_share")
    return f"{t['decision_mean_ms']:.0f}" + ("" if share is None else f" · {share * 100:.0f}%")


def endpointing_table(res: dict, names=("learned-all", "learned-acoustic", "smart-turn")) -> str:
    """decision = end of speech to turn declared over; ready = turn over and transcript in hand."""
    lines = [
        "| matched to | policy | FIR % [95% CI] | Δ FIR pp [CI] | decision p50 / p95 ms | decision mean ms · ended at first check "
        "| Δ decision p50 [CI] | ready p50 / p95 ms | Δ ready p50 [CI] | Δ ready p95 [CI] |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in res["matched"]:
        fname = f"fixed-{row['fixed_ms']}ms"
        star = " (headline)" if row["fixed_ms"] == res.get("headline_fixed_ms") else ""
        f = row["test"][fname]
        lines.append(
            f"| **{fname}**{star} | fixed | {f['fir'] * 100:.1f} {_iv(f['fir_ci'], True)} | | "
            f"{_ms(f['decision_p50_ms'])} / {_ms(f['decision_p95_ms'])} | {_mean_first(f).split(' ·')[0]} | | "
            f"{_ms(f['p50_ms'])} / {_ms(f['p95_ms'])} | | |"
        )
        for n in names:
            t = row["test"].get(n)
            if t is None:
                lines.append(f"| | {n} | no setting met the target on validation | | | | | | | |")
                continue
            d = t["diff_vs_fixed"]
            lines.append(
                f"| | {n} | {t['fir'] * 100:.1f} {_iv(t['fir_ci'], True)} | {d['fir'] * 100:+.1f} {_iv(d['fir_ci'], True)} | "
                f"{_ms(t['decision_p50_ms'])} / {_ms(t['decision_p95_ms'])} | {_mean_first(t)} | "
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


def padding_table(res: dict) -> str:
    """Human English test clips: AUC with and without the clips whose turn audio was zero-padded."""
    z = res["zero_padding_sensitivity"]
    first = next(iter(z["auc_human_test"].values()))
    lines = [
        f"| model | AUC, all human clips (n={first['n_all']}) | AUC, unpadded human clips (n={first['n_unpadded']}) |",
        "|---|---|---|",
    ]
    lines += [f"| {name} | {v['all']:.3f} | {v['unpadded']:.3f} |" for name, v in z["auc_human_test"].items()]
    p = z["padded_share_human_test"]
    lines += [
        "",
        f"Zero-padded turn audio (the recording ends < 200 ms after the last speech frame): {p['incomplete'] * 100:.1f}% of "
        f"{p['n_incomplete']} unfinished vs {p['complete'] * 100:.1f}% of {p['n_complete']} finished human test clips. "
        f"Trailing silence alone, no model: AUC {z['visible_trailing_ms_auc_human_test']:.3f} within the 200 ms the "
        f"endpointer sees, {z['trailing_ms_auc_human_test']:.3f} over the whole recording.",
    ]
    return "\n".join(lines)


def _first_audio(ep: dict, which: str) -> float | None:
    """tts_first_audio (ms after that turn's end of speech) of an episode's first or last turn, if answered."""
    turns = ep["turns"]
    if not turns:
        return None
    t = turns[0] if which == "first" else turns[-1]
    return t["marks_ms"].get("tts_first_audio") if t["status"] == "done" else None


def replay_paired_table(results: list[dict]) -> str:
    """The replays ran the same utterances under each endpointer, so they can be compared episode by
    episode: (a) every episode, timed from the end of the utterance to the first audio of the reply to
    its last turn (for an episode cut off early, that turn is the tail of the utterance); (b) the
    episodes whose first turn every endpointer answered."""
    import numpy as np

    files = [e["file"] for e in results[0]["episodes"]]
    if any([e["file"] for e in r["episodes"]] != files for r in results):
        return "(replays ran different episodes: no paired comparison)"
    last = {r["summary"]["policy"]: [_first_audio(e, "last") for e in r["episodes"]] for r in results}
    first = {r["summary"]["policy"]: [_first_audio(e, "first") for e in r["episodes"]] for r in results}
    joint = [i for i in range(len(files)) if all(v[i] is not None for v in first.values())]
    base = results[0]["summary"]["policy"]

    lines = [
        f"| endpointer | (a) episodes | (a) first audio p50 / p95 | (a) median paired Δ vs {base} "
        f"| (b) episodes | (b) first audio p50 / p95 | (b) median paired Δ vs {base} |",
        "|---|---|---|---|---|---|---|",
    ]
    all_idx = [i for i in range(len(files)) if all(v[i] is not None for v in last.values())]
    for name in last:
        a = np.array([last[name][i] for i in all_idx])
        a0 = np.array([last[base][i] for i in all_idx])
        b = np.array([first[name][i] for i in joint])
        b0 = np.array([first[base][i] for i in joint])
        da = "" if name == base else f"{np.median(a - a0):+.0f}"
        db = "" if name == base else f"{np.median(b - b0):+.0f}"
        lines.append(
            f"| {name} | {len(a)} | {np.percentile(a, 50):.0f} / {np.percentile(a, 95):.0f} | {da} "
            f"| {len(b)} | {np.percentile(b, 50):.0f} / {np.percentile(b, 95):.0f} | {db} |"
        )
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
    speech = [e for e in res["episodes"] if e["kind"].startswith("speech")]
    n_int = sum(e["interrupts"] for e in speech)
    n_ep = sum(1 for e in speech if e["interrupts"] > 0)
    t.append(f"{n_int} interrupts across {n_ep} speech episodes (an episode can interrupt more than one reply)")
    t.append(
        "times are server-side: speech onset (VAD frame) to the interrupt message sent; "
        "the browser's playback flush and the provider-side cancel are not timed"
    )
    return "\n".join(lines) + "\n\n" + "\n".join(f"- {x}" for x in t)
