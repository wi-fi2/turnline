"""Markdown tables from the result JSON files, so README numbers are generated, not typed."""

from __future__ import annotations


def _ms(x: float) -> str:
    return f"{x:.0f}"


def _iv(v: list[float], pct: bool = False) -> str:
    return f"[{v[0] * 100:.1f}, {v[1] * 100:.1f}]" if pct else f"[{v[0]:.0f}, {v[1]:.0f}]"


def endpointing_table(res: dict, names=("learned-all", "learned-acoustic", "smart-turn")) -> str:
    lines = [
        "| matched to | policy | FIR % [95% CI] | p50 ms [CI] | p95 ms [CI] | Δp50 vs fixed [CI] | Δp95 vs fixed [CI] |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in res["matched"]:
        fname = f"fixed-{row['fixed_ms']}ms"
        star = " (headline)" if row["fixed_ms"] == res.get("headline_fixed_ms") else ""
        f = row["test"][fname]
        lines.append(
            f"| **{fname}**{star} | fixed | {f['fir'] * 100:.1f} {_iv(f['fir_ci'], True)} | {_ms(f['p50_ms'])} {_iv(f['p50_ci'])} | "
            f"{_ms(f['p95_ms'])} {_iv(f['p95_ci'])} | | |"
        )
        for n in names:
            t = row["test"].get(n)
            if t is None:
                lines.append(f"| | {n} | no setting met the target on validation | | | | |")
                continue
            d = t["diff_vs_fixed"]
            lines.append(
                f"| | {n} | {t['fir'] * 100:.1f} {_iv(t['fir_ci'], True)} | {_ms(t['p50_ms'])} {_iv(t['p50_ci'])} | "
                f"{_ms(t['p95_ms'])} {_iv(t['p95_ci'])} | {d['p50_ms']:+.0f} {_iv(d['p50_ci'])} | "
                f"{d['p95_ms']:+.0f} {_iv(d['p95_ci'])} |"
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
