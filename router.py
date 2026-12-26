"""Reusable inference interface for the Consistency.AI doubt router."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "doubt_router_model.joblib"
VALID_TOPICS = ("Python basics", "DSA", "Aptitude")
LOW_CONFIDENCE_THRESHOLD = 0.55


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


def explain_prediction(question: str, top_k: int = 6) -> Dict[str, Any]:
    """Predict topic with probabilities, OOV detection, and top signal terms."""
    cleaned = (question or "").strip()
    if not cleaned:
        raise ValueError("Question must be a non-empty string.")

    model = load_model()
    tfidf = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]

    vec = tfidf.transform([cleaned])
    nnz = int(vec.nnz)
    is_oov = nnz == 0
    is_weak_match = nnz == 1

    proba = clf.predict_proba(vec)[0]
    classes = [str(c) for c in clf.classes_]
    scores = {cls: round(float(p), 4) for cls, p in zip(classes, proba)}
    best_idx = int(np.argmax(proba))
    best_topic = classes[best_idx]
    confidence = float(proba[best_idx])

    feature_names = tfidf.get_feature_names_out()
    top_features: List[Dict[str, Any]] = []
    if not is_oov:
        weights = clf.coef_[best_idx]
        indices = vec.indices
        values = vec.data
        contributions = [
            (str(feature_names[idx]), float(val * weights[idx]))
            for idx, val in zip(indices, values)
        ]
        contributions.sort(key=lambda item: item[1], reverse=True)
        for term, contrib in contributions[:top_k]:
            top_features.append({"term": term, "contribution": round(contrib, 4)})

    return {
        "question": cleaned,
        "topic": best_topic,
        "confidence": round(confidence, 4),
        "probabilities": scores,
        "matched_tokens": nnz,
        "is_oov": is_oov,
        "is_weak_match": is_weak_match,
        "needs_review": bool(is_oov or is_weak_match or confidence < LOW_CONFIDENCE_THRESHOLD),
        "top_features": top_features,
    }


def route_batch(questions: List[str]) -> List[Dict[str, Any]]:
    """Route a list of non-empty student questions with metadata."""
    results: List[Dict[str, Any]] = []
    for raw in questions:
        cleaned = (raw or "").strip()
        if not cleaned:
            continue
        info = explain_prediction(cleaned, top_k=3)
        top_terms = ", ".join(item["term"] for item in info["top_features"] if item["contribution"] > 0)
        results.append(
            {
                "question": cleaned,
                "topic": info["topic"],
                "confidence": info["confidence"],
                "status": (
                    "OOV — TA Review"
                    if info["is_oov"]
                    else (
                        "1-Token Match — TA Review"
                        if info["is_weak_match"]
                        else ("Low Confidence" if info["needs_review"] else "Auto-Routed")
                    )
                ),
                "matched_tokens": info["matched_tokens"],
                "signal_terms": top_terms or "None (intercept fallback)",
            }
        )
    return results


if __name__ == "__main__":
    samples = [
        "How do I iterate over a dictionary in Python?",
        "What is the time complexity of quicksort in the worst case?",
        "A train travels 120 km in 2 hours. What is its speed in m/s?",
    ]
    for sample in samples:
        topic, scores = route_with_confidence(sample)
        print(f"{topic:14s} ({scores[topic]:.2%}) | {sample}")
