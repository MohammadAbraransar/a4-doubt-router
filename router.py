"""Reusable inference interface for the Consistency.AI doubt router."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple

import joblib

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "doubt_router_model.joblib"
VALID_TOPICS = ("Python basics", "DSA", "Aptitude")


@lru_cache(maxsize=1)
def load_model():
    """Load the persisted scikit-learn TF-IDF + LogisticRegression pipeline."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {MODEL_PATH}. Run `python train.py` first."
        )
    return joblib.load(MODEL_PATH)


def route(question: str) -> str:
    """Route a student question to one of: 'Python basics', 'DSA', or 'Aptitude'."""
    cleaned = (question or "").strip()
    if not cleaned:
        raise ValueError("Question must be a non-empty string.")
    model = load_model()
    return str(model.predict([cleaned])[0])


def route_with_confidence(question: str) -> Tuple[str, Dict[str, float]]:
    """Return the predicted topic along with per-topic probability scores."""
    cleaned = (question or "").strip()
    if not cleaned:
        raise ValueError("Question must be a non-empty string.")
    model = load_model()
    proba = model.predict_proba([cleaned])[0]
    classes = [str(c) for c in model.classes_]
    scores = {cls: round(float(p), 4) for cls, p in zip(classes, proba)}
    best_topic = max(scores, key=scores.get)
    return best_topic, scores


if __name__ == "__main__":
    samples = [
        "How do I iterate over a dictionary in Python?",
        "What is the time complexity of quicksort in the worst case?",
        "A train travels 120 km in 2 hours. What is its speed in m/s?",
    ]
    for sample in samples:
        topic, scores = route_with_confidence(sample)
        print(f"{topic:14s} ({scores[topic]:.2%}) | {sample}")
