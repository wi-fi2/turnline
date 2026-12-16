"""Benchmarks that run the real pipeline: end-to-end replay, barge-in and noise, and ASR word error.

All three use EdAcc utterances whose speaker accent is labelled Indian English (see data.py).
Replays run in real time on the wall clock, so their latencies include every model call as it
happened on this machine; each result records the load average while it ran.
"""

from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path

import numpy as np

from .audio import load
from .budget import TraceLog, percentiles, read, stage_durations
from .replay import Episode, Step, run_episode
from .stats import ci, wer

RESULTS = Path("results")
TRACES = Path("traces")
LLM_CACHE = Path("recordings/llm")


IGNORE = "IGNORE_TIME_SEGMENT_IN_SCORING"  # EdAcc's marker for segments excluded from scoring


def edacc(root: Path) -> list[dict]:
    rows = [json.loads(line) for line in (root / "edacc" / "manifest.jsonl").open()]
    return [{**r, "path": root / "edacc" / r["file"]} for r in rows if r["text"].strip() != IGNORE]


def components(policy: str, llm_mode: str):
    from .agent import Components
    from .asr import LocalWhisper
    from .llm import DemoLLM, RecordedLLM
    from .server import make_endpointer
    from .tts import PiperTTS
    from .vad import SileroVAD

    asr = LocalWhisper("base", threads=2)
    # "demo" answers every turn with the recorded reply closest to the transcript, at the recorded
    # token timing: real provider latency without spending API quota.
    llm = DemoLLM(LLM_CACHE) if llm_mode == "demo" else RecordedLLM(LLM_CACHE, mode=llm_mode)
    return Components(
        asr=asr,
        llm=llm,
        # Same threads as the server. The committed results used the lessac voice (research-only licence, see tts.py).
        tts=PiperTTS(threads=2, voice="lessac"),
        endpointer=make_endpointer(policy),
        vad_factory=SileroVAD,
    )


def _load_stats(samples: list[float]) -> dict:
    return {"min": float(np.min(samples)), "median": float(np.median(samples)), "max": float(np.max(samples))}


async def replay_bench(root: Path, policy: str, n: int, seed: int, llm_mode: str, pace: float = 1.0) -> dict:
    """Each episode: one EdAcc utterance, then silence. Measures end of speech -> first audio, and
    counts premature turn ends (the agent deciding the turn was over inside the utterance)."""
    clips = [r for r in edacc(root) if 1.0 <= _dur(r["path"]) <= 12.0]
    random.Random(seed).shuffle(clips)
    clips = clips[:n]
    c = components(policy, llm_mode)
    trace_path = TRACES / f"replay-{policy}.jsonl"
    trace_path.unlink(missing_ok=True)
    log = TraceLog(trace_path)
    await run_episode(Episode("warmup", [Step(load(clips[0]["path"]), 2500)], tail_ms=500), c, pace=0)  # load models
    trace_path.unlink(missing_ok=True)
    episodes, loads = [], []
    for r in clips:
        loads.append(os.getloadavg()[0])
        ep = Episode(r["file"], [Step(load(r["path"]), 2500)], expected_turns=1, tail_ms=3000)
        res = await run_episode(ep, c, pace=pace, log=log)
        episodes.append({"file": r["file"], "premature": res["premature"], "decisions": res["decisions"], "turns": res["turns"]})
    turns = [t for t in read(trace_path) if t.get("status") == "done"]
    # The first turn of each episode is the one that answers the utterance (or cuts it off early).
    first = [t for t in read(trace_path) if t["turn"] == 1 and t.get("status") == "done"]
    summary = {
        "policy": c.endpointer.name,
        "episodes": len(episodes),
        "pace": pace,
        "premature_episodes": sum(1 for e in episodes if e["premature"]),
        "first_turn_marks_ms": percentiles(first),
        "all_turn_marks_ms": percentiles(turns),
        "stage_durations_ms": stage_durations(turns),
        "llm_sources": sorted({t.get("llm_source", "") for t in turns}),
        "load_avg_1m": _load_stats(loads),
    }
    out = {
        "summary": summary,
        "episodes": episodes,
        "seed": seed,
        "asr": c.asr.name,
        "tts": c.tts.name,
        "llm": getattr(c.llm, "model", "recorded openai/gpt-oss-20b replies (closest prompt)"),
        "llm_mode": llm_mode,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"replay_{policy}.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def _dur(path: Path) -> float:
    import soundfile as sf

    return sf.info(str(path)).duration


def _noise(kind: str, ms: float, rng: np.random.Generator) -> np.ndarray:
    n = int(16 * ms)
    if kind == "white":
        return (rng.standard_normal(n) * 0.05).astype(np.float32)
    if kind == "pink":
        x = np.cumsum(rng.standard_normal(n))
        x = x - np.convolve(x, np.ones(64) / 64, mode="same")
        return (x / (np.abs(x).max() + 1e-9) * 0.2).astype(np.float32)
    if kind == "clicks":  # door knocks / keyboard: short decaying bursts
        x = np.zeros(n, np.float32)
        for start in rng.integers(0, n - 800, 4):
            x[start : start + 800] += (rng.standard_normal(800) * np.exp(-np.arange(800) / 120) * 0.5).astype(np.float32)
        return x
    raise ValueError(kind)


def _mix(speech: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.standard_normal(len(speech)).astype(np.float32)
    p_s, p_n = np.mean(speech**2) + 1e-12, np.mean(noise**2)
    return (speech + noise * np.sqrt(p_s / (p_n * 10 ** (snr_db / 10)))).astype(np.float32)


async def barge_in_bench(root: Path, n: int, seed: int, llm_mode: str, policy: str = "fixed-700") -> dict:
    """Seeded fixture suite, replayed in real time while the agent is talking:
    - speech: a second utterance starts 200-1200 ms after the agent's first audio (should interrupt)
    - speech_snr5: the same at 5 dB SNR in white noise (should interrupt)
    - noise_white / noise_pink / noise_clicks: a non-speech burst instead (should not interrupt)
    """
    rng = np.random.default_rng(seed)
    clips = [r for r in edacc(root) if 1.5 <= _dur(r["path"]) <= 8.0]
    random.Random(seed).shuffle(clips)
    c = components(policy, llm_mode)
    trace_path = TRACES / "barge_in.jsonl"
    trace_path.unlink(missing_ok=True)
    log = TraceLog(trace_path)
    kinds = ["speech", "speech_snr5", "noise_white", "noise_pink", "noise_clicks"]
    per_kind = max(1, n // len(kinds))
    rows, loads = [], []
    for k, kind in enumerate(kinds):
        for i in range(per_kind):
            first = clips[(k * per_kind + i) % len(clips)]
            second = clips[(k * per_kind + i + 1) % len(clips)]
            after = float(rng.uniform(200, 1200))
            if kind == "speech":
                extra = load(second["path"])
            elif kind == "speech_snr5":
                extra = _mix(load(second["path"]), 5.0, rng)
            else:
                extra = _noise(kind.removeprefix("noise_"), 600, rng)
            ep = Episode(f"{kind}-{i}", [Step(load(first["path"]), 0), Step(extra, 1500, barge_in_after_ms=after)], tail_ms=2500)
            loads.append(os.getloadavg()[0])
            res = await run_episode(ep, c, pace=1.0, log=log)
            rows.append(
                {
                    "kind": kind,
                    "after_ms": round(after, 1),
                    "interrupts": res["interrupts"],
                    "audio_after_interrupt": res["audio_after_interrupt"],
                    "barge_in": res["barge_in"],
                }
            )
    summary = {"policy": policy, "per_kind": per_kind, "load_avg_1m": _load_stats(loads)}
    for kind in kinds:
        rs = [r for r in rows if r["kind"] == kind]
        summary[kind] = {
            "episodes": len(rs),
            "interrupted": sum(1 for r in rs if r["interrupts"] > 0),
            "audio_after_interrupt": sum(r["audio_after_interrupt"] for r in rs),
        }
    timing = [b for r in rows if r["kind"].startswith("speech") for b in r["barge_in"]]
    for key in ("onset_to_detect_ms", "detect_to_cancel_ms", "onset_to_cancel_ms"):
        v = np.array([b[key] for b in timing])
        if len(v):
            summary[key] = {
                "n": int(len(v)),
                "p50": float(np.percentile(v, 50)),
                "p95": float(np.percentile(v, 95)),
                "max": float(v.max()),
            }
    summary["cancelled_while_generating"] = sum(1 for b in timing if b["was_generating"])
    out = {"summary": summary, "episodes": rows, "seed": seed}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "barge_in.json").write_text(json.dumps(out, indent=1, default=float))
    return out


_FILLERS = {"uh", "um", "erm", "er", "ah", "hmm", "mm", "mhm", "uhm"}
_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _num(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + _num(n % 100))
    if n < 10000:
        return _num(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + _num(n % 1000))
    return " ".join(_ONES[int(d)] for d in str(n))


def normalise(text: str) -> list[str]:
    """Lower case, no punctuation, digits spelled out, hesitations dropped (both sides alike)."""
    t = text.lower().replace("%", " percent").replace("&", " and ")
    t = re.sub(r"<[^>]+>|\[[^\]]+\]", " ", t)
    t = re.sub(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])", " ", t)
    t = re.sub(r"\d+", lambda m: " " + _num(int(m.group())) + " ", t.replace(",", ""))
    t = re.sub(r"[^a-z' ]+", " ", t)
    return [w.strip("'") for w in t.split() if w.strip("'") and w.strip("'") not in _FILLERS]


def summarise_wer(rows: list[dict], seed: int = 0, b: int = 1000) -> dict:
    edits, words = np.array([r["edits"] for r in rows]), np.array([r["words"] for r in rows])
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(b):
        i = rng.integers(0, len(rows), len(rows))
        boots.append(edits[i].sum() / max(1, words[i].sum()))
    rtf = np.array([r["asr_s"] / r["audio_s"] for r in rows if r["audio_s"] > 0])
    return {
        "utterances": len(rows),
        "words": int(words.sum()),
        "wer": float(edits.sum() / words.sum()),
        "wer_ci": ci(np.array(boots)),
        "asr_s_p50": float(np.median([r["asr_s"] for r in rows])),
        "asr_s_p95": float(np.percentile([r["asr_s"] for r in rows], 95)),
        "rtf_p50": float(np.median(rtf)),
        "load_avg_1m": _load_stats([r["load"] for r in rows]),
    }


def _wer_row(file: str, edits: int, words: int, asr_s: float, n_samples: int, load_avg: float) -> dict:
    """The committed per-utterance record: counts and timings, no text."""
    return {
        "file": file,
        "edits": edits,
        "words": words,
        "asr_s": round(asr_s, 3),
        "audio_s": round(n_samples / 16000, 2),
        "load": round(load_avg, 1),
    }


def wer_bench(root: Path, model: str = "base", seed: int = 0, b: int = 1000, threads: int = 2) -> dict:
    from .asr import LocalWhisper

    asr = LocalWhisper(model, threads=threads)
    rows = []
    # Reference and hypothesis text stay out of results/ (EdAcc is CC-BY-SA conversational speech): they
    # go to an uncommitted file under traces/, and the committed result keeps per-utterance counts only.
    TRACES.mkdir(exist_ok=True)
    with (TRACES / f"wer_edacc_{model}_text.jsonl").open("w") as text_log:
        for r in edacc(root):
            audio = load(r["path"])
            tr = asr(audio, "en")
            e, n = wer(normalise(r["text"]), normalise(tr.text))
            text_log.write(json.dumps({"file": r["file"], "ref": r["text"], "hyp": tr.text}) + "\n")
            rows.append(_wer_row(r["file"], e, n, tr.seconds, len(audio), os.getloadavg()[0]))
    summary = {"asr": asr.name, "threads": threads, **summarise_wer(rows, seed, b)}
    out = {"summary": summary, "utterances": rows, "dataset": "edinburghcstr/edacc test, accent == Indian English, seeded sample"}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"wer_edacc_{model}.json").write_text(json.dumps(out, indent=1, default=float))
    return out
