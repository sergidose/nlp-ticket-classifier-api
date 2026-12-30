"""Candidate models, and the rule that sends unclear messages to a person."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

Floats = npt.NDArray[np.float64]


def _words() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)


def _characters() -> TfidfVectorizer:
    # Pieces of words cope with typos and endings: "tranfer", "transferred".
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)


def candidates() -> dict[str, Pipeline]:
    """From simplest to most complex."""
    return {
        "most frequent class": Pipeline([("words", _words()), ("clf", DummyClassifier())]),
        "words": Pipeline(
            [("words", _words()), ("clf", LogisticRegression(alpha=1 / 30, max_iter=2000))]
        ),
        "words + characters": Pipeline(
            [
                ("features", FeatureUnion([("words", _words()), ("chars", _characters())])),
                ("clf", LogisticRegression(alpha=1 / 30, max_iter=2000)),
            ]
        ),
    }


def top_predictions(model: Any, texts: list[str], n: int = 3) -> list[list[tuple[str, float]]]:
    """The n most likely intents for each text, best first."""
    result = []
    for row in model.predict_proba(texts):
        best = np.argsort(-row, kind="stable")[:n]
        result.append([(str(model.classes_[i]), float(row[i])) for i in best])
    return result


def choose_threshold(confidence: Floats, correct: npt.NDArray[np.bool_], target: float) -> float:
    """Lowest confidence at which the accepted messages reach the target accuracy.

    Returns a value above 1 (accept nothing) if the target cannot be reached.
    """
    order = np.argsort(-confidence, kind="stable")
    ranked = confidence[order]
    accuracy = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    # A threshold accepts every message with the same confidence, so only cut between values.
    last_of_value = np.append(ranked[1:] != ranked[:-1], True)
    valid = np.flatnonzero((accuracy >= target) & last_of_value)
    return float(ranked[valid[-1]]) if len(valid) else 1.01


def calibration_error(confidence: Floats, correct: npt.NDArray[np.bool_], bins: int = 10) -> float:
    """Average gap between the stated confidence and the real hit rate."""
    bucket = np.minimum((confidence * bins).astype(int), bins - 1)
    return float(
        sum(
            abs(correct[bucket == b].mean() - confidence[bucket == b].mean()) * (bucket == b).mean()
            for b in np.unique(bucket)
        )
    )
