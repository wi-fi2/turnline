"""The learned endpointer: gradient boosting over prosodic, pause and transcript features."""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import features as F

FEATURE_SETS = {
    "acoustic": F.ACOUSTIC + ["is_hindi"],
    "text": F.TEXT + ["is_hindi"],
    "all": F.NAMES,
}


def matrix(rows: list[dict], names: list[str]) -> np.ndarray:
    out = np.zeros((len(rows), len(names)), dtype=np.float32)
    for i, r in enumerate(rows):
        tx = F.textual(r["transcript"] or "", r["language"], r["asr_logprob"] or 0.0)
        full = {**r["acoustic"], **tx, "is_hindi": float(r["language"] == "hin")}
        out[i] = [full[n] for n in names]
    return out


@dataclass
class Endpointer:
    names: list[str]
    clf: object = field(repr=False)
    meta: dict = field(default_factory=dict)

    @property
    def needs_text(self) -> bool:
        return any(n in F.TEXT for n in self.names)

    def score(self, x: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(x)[:, 1]

    def score_one(self, acoustic: dict, transcript: str, language: str, logprob: float) -> tuple[float, float]:
        """(probability the turn is complete, seconds taken) for one live turn."""
        t0 = time.perf_counter()
        full = {**acoustic, **F.textual(transcript, language, logprob), "is_hindi": float(language == "hin")}
        p = float(self.score(np.array([[full[n] for n in self.names]], dtype=np.float32))[0])
        return p, time.perf_counter() - t0

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps({"names": self.names, "clf": self.clf, "meta": self.meta}))

    @classmethod
    def load(cls, path: Path) -> Endpointer:
        # Only load models you trained yourself: pickle runs code on load.
        d = pickle.loads(path.read_bytes())  # noqa: S301
        return cls(d["names"], d["clf"], d["meta"])


def train(rows: list[dict], feature_set: str = "all", seed: int = 0) -> Endpointer:
    from sklearn.ensemble import HistGradientBoostingClassifier

    names = FEATURE_SETS[feature_set]
    x = matrix(rows, names)
    y = np.array([r["complete"] for r in rows], dtype=int)
    clf = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=seed,
    )
    clf.fit(x, y)
    return Endpointer(names, clf, {"feature_set": feature_set, "n_train": len(rows), "seed": seed, "iterations": int(clf.n_iter_)})
