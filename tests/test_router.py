"""Automated tests for the Consistency.AI doubt router and dataset."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import pytest

from router import (
    VALID_TOPICS,
    explain_prediction,
    route,
    route_batch,
    route_with_confidence,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "student_doubts.csv"


def test_dataset_meets_minimum_size_balance_and_cleanliness():
    with DATA_PATH.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 60
    counts = Counter(r["topic"].strip() for r in rows)
    for topic in VALID_TOPICS:
        assert counts[topic] >= 20
    questions = [r["question"].strip() for r in rows]
    assert all(questions), "Dataset contains empty questions."
    assert len(questions) == len(set(questions)), "Dataset contains duplicate questions."


def test_route_returns_expected_topics_for_clear_questions():
    assert route("How do I iterate over a dictionary in Python?") == "Python basics"
    assert route("What is the time complexity of binary search on a sorted array?") == "DSA"
    assert route("A train travels 120 km in 2 hours. What is its speed in m/s?") == "Aptitude"


def test_route_rejects_blank_and_non_string_input():
    with pytest.raises(ValueError):
        route("")
    with pytest.raises(ValueError):
        route("   \n\t  ")
    with pytest.raises(ValueError):
        route(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        route(123)  # type: ignore[arg-type]


def test_route_with_confidence_probabilities_sum_to_one():
    topic, scores = route_with_confidence("How do I reverse a linked list iteratively?")
    assert topic in VALID_TOPICS
    assert set(scores.keys()) == set(VALID_TOPICS)
    assert abs(sum(scores.values()) - 1.0) < 0.01


def test_explain_prediction_flags_zero_token_oov_input():
    res = explain_prediction("Zebra xylophone quantum nebula")
    assert res["is_oov"] is True
    assert res["matched_tokens"] == 0
    assert res["needs_review"] is True
    assert res["top_features"] == []


def test_explain_prediction_flags_single_token_weak_match():
    res = explain_prediction("How many diagonals does a regular octagon have?")
    assert res["matched_tokens"] == 1
    assert res["is_weak_match"] is True
    assert res["needs_review"] is True


def test_route_batch_skips_empty_lines_and_tags_status():
    results = route_batch(
        [
            "What is a tuple in Python?",
            "   ",
            "How many diagonals does a regular octagon have?",
        ]
    )
    assert len(results) == 2
    assert results[0]["topic"] == "Python basics"
    assert results[1]["status"] == "1-Token Match — TA Review"


def test_auth_register_authenticate_and_persist_history(tmp_path, monkeypatch):
    import auth

    monkeypatch.setenv("A4_AUTH_DB", str(tmp_path / "test_users.db"))
    user = auth.register_user("Ananya Sharma", "Ananya@College.EDU", "secret123")
    assert user["email"] == "ananya@college.edu"

    # Duplicate registration fails
    with pytest.raises(ValueError, match="already exists"):
        auth.register_user("Ananya Copy", "ananya@college.edu", "secret123")

    # Wrong password rejected
    with pytest.raises(ValueError, match="Invalid email or password"):
        auth.authenticate_user("ananya@college.edu", "wrongpass")

    # Correct login succeeds
    logged = auth.authenticate_user("ANANYA@college.edu", "secret123")
    assert logged["id"] == user["id"]

    # History & threshold persist cleanly
    auth.save_user_threshold(user["id"], 0.7)
    auth.add_user_history(user["id"], "What is a tuple?", "Python basics", 0.63, "Auto")
    hist = auth.get_user_history(user["id"])
    assert len(hist) == 1
    assert hist[0]["question"] == "What is a tuple?"
    assert auth.authenticate_user("ananya@college.edu", "secret123")["threshold"] == 0.7
