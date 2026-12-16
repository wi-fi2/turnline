"""Write results/replay_spans.json for the project page from the local replay traces.

traces/ stays out of git. This keeps only what the page's replayer needs: per-turn stage spans,
which stages ran over budget, and the recorded reply text (gpt-oss-20b, from recordings/llm).
Whisper transcripts of the EdAcc clips are dropped, so no EdAcc text is redistributed.
"""

import json
from pathlib import Path

TRACES = Path("traces")
OUT = Path("results/replay_spans.json")
POLICIES = {"fixed": "replay-fixed-700.jsonl", "learned": "replay-learned.jsonl", "smart-turn": "replay-smart-turn.jsonl"}


def r1(x: float | None) -> float | None:
    return None if x is None else round(x, 1)


def main() -> None:
    replies: list[str] = []
    budget = None
    out: dict[str, list[dict]] = {}
    for key, name in POLICIES.items():
        rows = [json.loads(line) for line in (TRACES / name).read_text().splitlines() if line.strip()]
        turns = []
        for t in (r for r in rows if r.get("type") == "turn"):
            budget = budget or t["budget"]
            reply = t.get("spoken")
            if reply and reply not in replies:
                replies.append(reply)
            turns.append(
                {
                    "turn": t["turn"],
                    "status": t["status"],
                    "endpoint_ms": r1(t["marks_ms"].get("endpoint")),
                    "spans": [[s["name"], r1(s["start_ms"]), r1(s["end_ms"])] for s in t.get("spans", []) if s["name"] != "endpoint"],
                    "over_budget": t.get("over_budget", []),
                    "reply": replies.index(reply) if reply else None,
                }
            )
        out[key] = turns
    doc = {
        "about": "Per-turn stage spans from the three live replays, in run order; written by scripts/export_site.py from traces/.",
        "budget_ms": budget,
        "replies": replies,
        "turns": out,
    }
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {OUT}: {sum(len(v) for v in out.values())} turns, {len(replies)} replies")


if __name__ == "__main__":
    main()
