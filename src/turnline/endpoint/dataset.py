"""Turn every benchmark clip into one cached row: VAD regions, features, transcript, Smart Turn score,
and the measured time each of those took. Resumable: rows already in the cache are skipped."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from ..audio import load
from ..vad import FRAME, FRAME_MS, SR, SileroVAD, speech_regions
from . import features as F

CHECK_MS = 200.0  # the endpointer is consulted once the VAD has heard this much silence


def turn_audio(audio: np.ndarray, regions: list[tuple[int, int]], check_ms: float = CHECK_MS) -> np.ndarray:
    """The audio a live system would hold when the endpointer runs: up to the last speech frame plus
    `check_ms` of whatever the recording has after it (zero-padded if the recording stops sooner)."""
    end = regions[-1][1] * FRAME if regions else len(audio)
    want = end + int(check_ms * SR / 1000)
    x = audio[:want]
    return np.pad(x, (0, want - len(x))) if len(x) < want else x


def intra_pauses(regions: list[tuple[int, int]], min_ms: float = CHECK_MS) -> list[float]:
    """Silent gaps between speech regions inside a clip: pauses the speaker made and then resumed."""
    gaps = [(b[0] - a[1]) * FRAME_MS for a, b in zip(regions, regions[1:])]
    return [g for g in gaps if g >= min_ms]


def _order(rows: list[dict]) -> list[dict]:
    """A fixed pseudo-random order, so a pass stopped early has processed a random sample of every split."""
    return sorted(rows, key=lambda r: hashlib.sha256(b"order:" + r["id"].encode()).hexdigest())  # salted: independent of split_of


def _todo(root: Path, cache: Path, keep) -> list[dict]:
    from ..data import load_manifest

    seen = {json.loads(line)["id"] for line in cache.open()} if cache.exists() else set()
    return _order([r for r in load_manifest(root) if r["id"] not in seen and keep(r)])


def _progress(i: int, n: int, t_start: float) -> None:
    if (i + 1) % 100 == 0:
        rate = (time.time() - t_start) / (i + 1)
        print(
            f"{i + 1}/{n} clips, {rate:.2f} s/clip, ~{rate * (n - i - 1) / 60:.0f} min left, load {os.getloadavg()[0]:.0f}", flush=True
        )


def build_acoustic(root: Path, out: Path) -> None:
    """Pass 1, every clip: VAD regions, prosodic features, and the Smart Turn score with its run time."""
    from .smartturn import SmartTurn

    out.mkdir(parents=True, exist_ok=True)
    cache = out / "acoustic.jsonl"
    rows = _todo(root, cache, lambda r: True)
    vad, st = SileroVAD(), SmartTurn(threads=1)
    t_start = time.time()
    print(f"acoustic pass: {len(rows)} clips", flush=True)
    with cache.open("a") as fh:
        for i, r in enumerate(rows):
            audio = load(root / "clips" / f"{r['id']}.flac")
            probs = vad.probs(audio)
            regions = speech_regions(probs)
            rec = {"id": r["id"], "regions": regions}
            if regions:
                turn = turn_audio(audio, regions)
                t0 = time.perf_counter()
                ac = F.acoustic(turn, regions)
                feat_s = time.perf_counter() - t0
                t0 = time.perf_counter()
                p_st = st(turn)
                st_s = time.perf_counter() - t0
                rec.update(
                    {
                        "n_samples": len(audio),
                        "pauses_ms": intra_pauses(regions),
                        "trailing_ms": (len(probs) - regions[-1][1]) * FRAME_MS,
                        "acoustic": ac,
                        "acoustic_s": feat_s,
                        "turn_s": len(turn) / SR,
                        "smart_turn": p_st,
                        "smart_turn_s": st_s,
                        "load": round(os.getloadavg()[0], 1),
                    }
                )
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            _progress(i, len(rows), t_start)


def build_asr(root: Path, out: Path, model: str = "base", languages=("eng",), threads: int = 2, limit: int | None = None) -> None:
    """Pass 2: Whisper transcripts (and their run time) of the same turn audio. Whisper-base writes
    Hindi in Urdu script, so only English is transcribed by default (see README)."""
    from ..asr import LANG_CODES, LocalWhisper

    out.mkdir(parents=True, exist_ok=True)
    cache = out / "asr.jsonl"
    done = sum(1 for _ in cache.open()) if cache.exists() else 0
    rows = _todo(root, cache, lambda r: r["language"] in languages)
    if limit is not None:
        rows = rows[: max(0, limit - done)]  # the fixed order makes the first `limit` clips a seeded sample
    vad, asr = SileroVAD(), LocalWhisper(model, threads=threads)
    t_start = time.time()
    print(f"ASR pass: {len(rows)} clips with {asr.name}", flush=True)
    with cache.open("a") as fh:
        for i, r in enumerate(rows):
            audio = load(root / "clips" / f"{r['id']}.flac")
            regions = speech_regions(vad.probs(audio))
            if not regions:
                continue
            tr = asr(turn_audio(audio, regions), LANG_CODES[r["language"]])
            fh.write(
                json.dumps(
                    {
                        "id": r["id"],
                        "asr_model": asr.name,
                        "transcript": tr.text,
                        "asr_logprob": tr.logprob,
                        "asr_s": tr.seconds,
                        "asr_load": round(os.getloadavg()[0], 1),
                    }
                )
                + "\n"
            )
            fh.flush()
            _progress(i, len(rows), t_start)


def load_rows(root: Path, out: Path, need_asr: bool = False) -> list[dict]:
    """Manifest rows joined with both passes. Clips where the VAD found no speech are dropped."""
    from ..data import load_manifest

    def read(name):
        p = out / name
        return {d["id"]: d for d in map(json.loads, p.open())} if p.exists() else {}

    ac, asr = read("acoustic.jsonl"), read("asr.jsonl")
    rows = []
    for r in load_manifest(root):
        a = ac.get(r["id"])
        if not a or not a.get("regions"):
            continue
        t = asr.get(r["id"])
        if need_asr and t is None:
            continue
        rows.append({**r, **a, **(t or {"transcript": None, "asr_logprob": None, "asr_s": None})})
    return rows
