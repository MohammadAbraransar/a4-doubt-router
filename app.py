"""One-page Streamlit demo for the Consistency.AI Doubt Router (A4)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from router import route_with_confidence

ROOT = Path(__file__).resolve().parent
METRICS_PATH = ROOT / "artifacts" / "metrics.json"
CM_PATH = ROOT / "artifacts" / "confusion_matrix.png"

TOPIC_META = {
    "Python basics": {
        "color": "#2563EB",
        "bg": "#EFF6FF",
        "note": "Syntax, data types, loops, functions, OOP, files, and debugging.",
    },
    "DSA": {
        "color": "#0284C7",
        "bg": "#E0F2FE",
        "note": "Data structures, algorithms, complexity analysis, and problem-solving patterns.",
    },
    "Aptitude": {
        "color": "#0F766E",
        "bg": "#CCFBF1",
        "note": "Quantitative math, probability, combinatorics, series, and logical reasoning.",
    },
}

SAMPLE_DOUBTS = [
    "Why does list.append() return None in Python?",
    "How do I detect a cycle in a linked list using two pointers?",
    "A shirt marked at Rs 800 is sold at 20% discount. What is the selling price?",
    "How do I find the frequency of elements in a list with minimal code?",
    "How do I check if a string is a palindrome using slicing?",
    "How many permutations can be formed from the letters of APPLE?",
]

st.set_page_config(
    page_title="Consistency.AI Doubt Router",
    page_icon="🧭",
    layout="centered",
)

st.markdown(
    """
    <style>
    .hero-card {
        background: linear-gradient(135deg, #2563EB 0%, #4FB3F0 100%);
        color: #FFFFFF;
        padding: 1.4rem 1.6rem;
        border-radius: 16px;
        margin-bottom: 1.25rem;
    }
    .hero-card h1 { margin: 0 0 0.25rem 0; font-size: 1.75rem; color: #FFFFFF; }
    .hero-card p { margin: 0; font-size: 0.98rem; opacity: 0.95; }
    .result-badge {
        padding: 1rem 1.2rem;
        border-radius: 12px;
        margin-top: 0.5rem;
        margin-bottom: 0.75rem;
    }
    </style>
    <div class="hero-card">
        <h1>Consistency.AI Doubt Router</h1>
        <p>Automatically sort student doubts into <strong>Python basics</strong>, <strong>DSA</strong>, or <strong>Aptitude</strong> using TF-IDF + Logistic Regression.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "doubt_input" not in st.session_state:
    st.session_state["doubt_input"] = SAMPLE_DOUBTS[0]

st.caption("Try a sample doubt (including tricky cross-topic ones):")
cols = st.columns(2)
for idx, sample in enumerate(SAMPLE_DOUBTS):
    if cols[idx % 2].button(sample, key=f"sample_{idx}", use_container_width=True):
        st.session_state["doubt_input"] = sample

question = st.text_area(
    "Enter a student's question:",
    key="doubt_input",
    height=95,
    placeholder="e.g. When should I use a hash map instead of nested loops?",
)

if st.button("Route Question", type="primary", use_container_width=True):
    cleaned = question.strip()
    if not cleaned:
        st.warning("Please enter a student question first.")
    else:
        topic, scores = route_with_confidence(cleaned)
        confidence = scores[topic]
        meta = TOPIC_META[topic]

        st.markdown(
            f"""
            <div class="result-badge" style="background:{meta['bg']}; border-left:5px solid {meta['color']};">
                <div style="font-size:0.82rem; font-weight:600; color:#475569; text-transform:uppercase; letter-spacing:0.04em;">
                    Routed Topic
                </div>
                <div style="font-size:1.5rem; font-weight:700; color:#0B1220; margin:0.15rem 0;">
                    {topic} &nbsp;<span style="font-size:1rem; font-weight:600; color:{meta['color']};">({confidence:.1%} confidence)</span>
                </div>
                <div style="font-size:0.9rem; color:#334155;">{meta['note']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if confidence < 0.55:
            st.info(
                "Low confidence prediction — in production, this doubt should be flagged for human TA review "
                "or multi-topic tagging."
            )

        prob_df = pd.DataFrame(
            [{"Topic": k, "Probability": v} for k, v in scores.items()]
        ).sort_values("Probability", ascending=False)
        st.bar_chart(prob_df.set_index("Topic"), color="#2563EB", height=220)

st.divider()
st.subheader("Model Evaluation Snapshot")
if METRICS_PATH.exists():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    m1, m2, m3 = st.columns(3)
    m1.metric("Dataset Size", f"{metrics['dataset_size']} doubts")
    m2.metric("Held-Out Test Acc.", f"{metrics['test_accuracy']:.1%}")
    m3.metric(
        "5-Fold CV Acc.",
        f"{metrics['cv_5fold_logreg_mean']:.1%}",
        f"± {metrics['cv_5fold_logreg_std']:.1%}",
    )
    if CM_PATH.exists():
        st.image(str(CM_PATH), caption="Confusion matrix on the 25% stratified held-out test split.", use_container_width=True)
else:
    st.warning("Run `python train.py` to generate model artifacts and evaluation metrics.")
