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
        import sklearn

        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {**self.meta, "sklearn_version": sklearn.__version__}
        path.write_bytes(pickle.dumps({"names": self.names, "clf": self.clf, "meta": meta}))

    @classmethod
    def load(cls, path: Path, sklearn_version: str | None) -> Endpointer:
        """`sklearn_version` is the version the pickle was written with (recorded in endpointer.json).
        It is checked before unpickling: a scikit-learn model pickle is only reliable in that version."""
        check_sklearn(sklearn_version, path.name)
        # Only load models you trained yourself: pickle runs code on load.
        d = pickle.loads(path.read_bytes())  # noqa: S301
        return cls(d["names"], d["clf"], d["meta"])


def _minor(version: str) -> tuple[int, ...]:
    return tuple(int(p) for p in version.split(".")[:2])


def check_sklearn(recorded: str | None, what: str = "the endpointer") -> None:
    """Raise a clear error unless the installed scikit-learn has the recorded major.minor version."""
    import sklearn

    if recorded is None:
        raise RuntimeError(f"{what}: no scikit-learn version recorded; retrain with `turnline train-endpoint`")
    if _minor(sklearn.__version__) != _minor(recorded):
        raise RuntimeError(
            f"{what} was pickled with scikit-learn {recorded}, but {sklearn.__version__} is installed, and pickled "
            f"scikit-learn models do not load reliably across versions. Install scikit-learn~={'.'.join(recorded.split('.')[:2])}.0 "
            "(as pyproject.toml pins) or retrain with `turnline train-endpoint`."
        )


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
