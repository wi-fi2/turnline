"""End-of-turn features: prosody and pauses from the audio, and cues from the partial transcript.

All acoustic features are computed on the audio up to the last frame the VAD called speech, so the
trailing silence that happens to be in a recording (which differs between data sources) cannot leak
into the model. How long the current pause has lasted is decided by the policy, not learned.
"""

from __future__ import annotations

import re

import numpy as np

SR = 16_000
HOP = 320  # 20 ms analysis hop
WIN = 640  # 40 ms analysis window
HOP_S = HOP / SR
F0_MIN, F0_MAX = 70.0, 400.0

# Words that rarely end a finished turn. Lists are short and hand-written on purpose.
CONTINUERS = {
    "eng": {
        "and",
        "but",
        "or",
        "so",
        "because",
        "cause",
        "if",
        "then",
        "that",
        "which",
        "who",
        "when",
        "while",
        "although",
        "the",
        "a",
        "an",
        "to",
        "of",
        "for",
        "with",
        "in",
        "on",
        "at",
        "from",
        "my",
        "your",
        "our",
        "their",
        "is",
        "are",
        "was",
        "were",
        "be",
        "i",
        "we",
        "you",
        "it's",
        "i'm",
        "like",
        "about",
        "into",
        "as",
        "than",
        "just",
        "um",
        "uh",
        "er",
        "erm",
        "hmm",
        "mm",
        "well",
    },
    "hin": {
        "और",
        "लेकिन",
        "पर",
        "या",
        "तो",
        "कि",
        "क्योंकि",
        "अगर",
        "जब",
        "जो",
        "की",
        "का",
        "के",
        "को",
        "में",
        "से",
        "पे",
        "मतलब",
        "यानी",
        "फिर",
        "भी",
        "उम",
        "उम्म",
        "अं",
        "हम्म",
        "वो",
        "ये",
        "मैं",
    },
}
FILLERS = {"um", "uh", "er", "erm", "hmm", "mm", "उम", "उम्म", "अं", "हम्म"}
QUESTION_ENDINGS = {"eng": {"?"}, "hin": {"?", "क्या"}}


def frames(x: np.ndarray, win: int = WIN, hop: int = HOP) -> np.ndarray:
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def energy_db(x: np.ndarray) -> np.ndarray:
    f = frames(x)
    return 10 * np.log10(np.mean(f**2, axis=1) + 1e-10)


def pitch_track(x: np.ndarray) -> np.ndarray:
    """F0 in Hz per 20 ms hop by normalised autocorrelation; NaN where unvoiced."""
    f = frames(x)
    f = f - f.mean(axis=1, keepdims=True)
    f = f * np.hanning(WIN)[None, :]
    spec = np.fft.rfft(f, n=2 * WIN, axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, axis=1)[:, :WIN]
    ac = ac / (ac[:, :1] + 1e-12)
    lo, hi = int(SR / F0_MAX), int(SR / F0_MIN)
    seg = ac[:, lo:hi]
    lag = seg.argmax(axis=1) + lo
    peak = seg.max(axis=1)
    db = 10 * np.log10(np.mean(f**2, axis=1) + 1e-10)
    voiced = (peak > 0.45) & (db > np.percentile(db, 90) - 30)
    return np.where(voiced, SR / lag, np.nan)


def _slope(y: np.ndarray) -> float:
    ok = ~np.isnan(y)
    if ok.sum() < 3:
        return 0.0
    t = np.arange(len(y))[ok] * HOP_S
    return float(np.polyfit(t, y[ok], 1)[0])


def _peaks(env: np.ndarray, floor: float) -> int:
    """Local maxima above `floor` at least 100 ms apart: a rough syllable-nucleus count."""
    count, last = 0, -10
    for i in range(1, len(env) - 1):
        if env[i] > floor and env[i] >= env[i - 1] and env[i] > env[i + 1] and i - last >= 5:
            count, last = count + 1, i
    return count


ACOUSTIC = [
    "speech_s",
    "final_run_s",
    "n_pauses",
    "mean_pause_ms",
    "max_pause_ms",
    "f0_median_st",
    "f0_range_st",
    "f0_final_rel_st",
    "f0_slope_500",
    "f0_slope_1000",
    "voiced_last_500",
    "energy_final_rel_db",
    "energy_slope_300",
    "energy_slope_600",
    "rate_all",
    "rate_last_1s",
    "rate_ratio",
]
TEXT = [
    "n_words",
    "ends_terminal",
    "ends_question",
    "ends_comma",
    "ends_no_punct",
    "ends_ellipsis",
    "last_continuer",
    "last_filler",
    "last_word_len",
    "asr_logprob",
]
NAMES = ACOUSTIC + TEXT + ["is_hindi"]


def acoustic(audio: np.ndarray, regions: list[tuple[int, int]], frame_samples: int = 512) -> dict[str, float]:
    """`regions` are VAD speech regions in frames of `frame_samples`; the turn is cut at the last one."""
    if not regions:
        return dict.fromkeys(ACOUSTIC, 0.0)
    end = regions[-1][1] * frame_samples
    x = audio[: max(end, WIN)]
    fs_ms = frame_samples * 1000 / SR
    gaps = [(b[0] - a[1]) * fs_ms for a, b in zip(regions, regions[1:])]
    pauses = [g for g in gaps if g >= 200]
    speech_s = sum(b - a for a, b in regions) * frame_samples / SR
    f0 = pitch_track(x)
    st = 12 * np.log2(f0 / 100.0)
    med = float(np.nanmedian(st)) if np.isfinite(st).any() else 0.0
    n500, n1000, n200 = int(0.5 / HOP_S), int(1.0 / HOP_S), int(0.2 / HOP_S)
    last200 = st[-n200:]
    db = energy_db(x)
    speech_db = float(np.median(db[db > np.percentile(db, 90) - 30]))
    env = np.convolve(db, np.ones(3) / 3, mode="same")
    floor = speech_db - 6
    rate_all = _peaks(env, floor) / max(speech_s, 0.2)
    rate_last = _peaks(env[-n1000:], floor) / min(1.0, len(env) * HOP_S)
    return {
        "speech_s": speech_s,
        "final_run_s": (regions[-1][1] - regions[-1][0]) * frame_samples / SR,
        "n_pauses": float(len(pauses)),
        "mean_pause_ms": float(np.mean(pauses)) if pauses else 0.0,
        "max_pause_ms": float(np.max(pauses)) if pauses else 0.0,
        "f0_median_st": med,
        "f0_range_st": float(np.nanpercentile(st, 90) - np.nanpercentile(st, 10)) if np.isfinite(st).sum() > 2 else 0.0,
        "f0_final_rel_st": float(np.nanmedian(last200) - med) if np.isfinite(last200).any() else 0.0,
        "f0_slope_500": _slope(st[-n500:]),
        "f0_slope_1000": _slope(st[-n1000:]),
        "voiced_last_500": float(np.isfinite(st[-n500:]).mean()),
        "energy_final_rel_db": float(np.mean(db[-n200:]) - speech_db),
        "energy_slope_300": _slope(db[-int(0.3 / HOP_S) :]),
        "energy_slope_600": _slope(db[-int(0.6 / HOP_S) :]),
        "rate_all": rate_all,
        "rate_last_1s": rate_last,
        "rate_ratio": rate_last / rate_all if rate_all > 0 else 0.0,
    }


_WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?", re.UNICODE)


def textual(transcript: str, language: str = "eng", logprob: float = 0.0) -> dict[str, float]:
    t = transcript.strip()
    words = [w.lower() for w in _WORD.findall(t)]
    last = words[-1] if words else ""
    tail = t[-3:] if t else ""
    continuers = CONTINUERS.get(language, CONTINUERS["eng"])
    return {
        "n_words": float(len(words)),
        "ends_terminal": float(t.endswith((".", "!", "?", "।")) and not t.endswith("...")),
        "ends_question": float(t.endswith("?") or last in QUESTION_ENDINGS.get(language, set())),
        "ends_comma": float(t.endswith((",", ";", ":", "-"))),
        "ends_no_punct": float(bool(t) and t[-1].isalnum()),
        "ends_ellipsis": float(tail.endswith("...") or tail.endswith("…")),
        "last_continuer": float(last in continuers),
        "last_filler": float(last in FILLERS),
        "last_word_len": float(len(last)),
        "asr_logprob": float(logprob),
    }


def vector(ac: dict[str, float], tx: dict[str, float], language: str) -> np.ndarray:
    row = {**ac, **tx, "is_hindi": float(language == "hin")}
    return np.array([row[n] for n in NAMES], dtype=np.float32)
