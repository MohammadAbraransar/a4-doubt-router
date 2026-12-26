"""Consistency.AI Doubt Router — Interactive Triage Copilot (Assignment A4)."""

from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from auth import (
    add_user_history,
    authenticate_user,
    clear_user_history,
    get_user_history,
    register_user,
    save_user_threshold,
)
from router import (
    LOW_CONFIDENCE_THRESHOLD,
    explain_prediction,
    route_batch,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "student_doubts.csv"
METRICS_PATH = ROOT / "artifacts" / "metrics.json"
CM_PATH = ROOT / "artifacts" / "confusion_matrix.png"

TOPIC_META = {
    "Python basics": {
        "color": "#2563EB",
        "bg": "#EFF6FF",
        "border": "#BFDBFE",
        "icon": "🐍",
        "note": "Syntax, data types, loops, functions, OOP, exceptions, file I/O, and debugging.",
    },
    "DSA": {
        "color": "#0284C7",
        "bg": "#E0F2FE",
        "border": "#7DD3FC",
        "icon": "🧩",
        "note": "Data structures, algorithms, Big-O complexity, and problem-solving patterns.",
    },
    "Aptitude": {
        "color": "#0F766E",
        "bg": "#ECFDF5",
        "border": "#99F6E4",
        "icon": "📐",
        "note": "Quantitative math, probability, combinatorics, series, and logical reasoning.",
    },
}

STANDARD_SAMPLES = [
    ("Python", "Why does list.append() return None when I assign it back to my variable?"),
    ("DSA", "How do I detect a cycle in a linked list using Floyd's slow and fast pointers?"),
    ("Aptitude", "A shirt marked at Rs 800 is sold at 20% discount. What is the selling price?"),
]

TRICKY_SAMPLES = [
    ("Overlap", "How do I join a list of words into one string separated by commas?"),
    ("Polysemy", "In a certain code, CAT is written as DBU. How is DOG written in that code?"),
    ("1-Token", "How many diagonals does a regular octagon have?"),
]

MIXED_BATCH_TEXT = "\n".join(
    [
        "What is the difference between a list and a tuple?",
        "Explain Kadane's algorithm for maximum subarray sum.",
        "What is the probability of rolling two sixes on two dice?",
        "How do I handle ZeroDivisionError in Python?",
    ]
)

EDGE_BATCH_TEXT = "\n".join(
    [
        "How many diagonals does a regular octagon have?",
        "Why do I get a KeyError when accessing a missing dictionary entry?",
        "How do I join a list of words into one string separated by commas?",
        "Zebra xylophone quantum nebula",
    ]
)

ERROR_REASONS = {
    "Statements: All pens are books. Some books are bags. Does it follow that some pens are bags?": (
        "Single filler-word match ('does')",
        "Scikit-learn's English stopword list keeps 'does'. Because no syllogism words appeared in training, "
        "'does' gets L2-normalized weight 1.0 and dominates toward Python basics ('Why does...', 'What does...').",
    ),
    "How many diagonals does a regular octagon have?": (
        "Single filler-word match ('does')",
        "Geometry terms ('diagonals', 'regular', 'octagon') were unseen in training. Only 'does' matched, "
        "producing the exact same 63.0% Python basics prediction as the syllogism question.",
    ),
    "In a certain code, CAT is written as DBU. How is DOG written in that code?": (
        "Polysemous keyword ('code')",
        "The word 'code' correlates strongly with Python questions in the training set, confusing a coding-decoding "
        "logical reasoning puzzle with programming.",
    ),
    "How do I join a list of words into one string separated by commas?": (
        "Shared Python / DSA vocabulary",
        "Unigrams 'list' and 'string' appear heavily in DSA questions ('linked list', 'permutations of a string'), "
        "tipping a razor-thin 41.6% vs 39.3% prediction toward DSA.",
    ),
    "How do I format floating point numbers to two decimal places using an f-string?": (
        "Sparse Python-specific vocabulary",
        "Tokens like 'floating', 'decimal', and 'f-string' were unseen in the small split, leaving 'string' and "
        "'using' to pull the linear model toward DSA.",
    ),
}


@st.cache_data
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_metrics() -> dict | None:
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def record_history(result: dict, threshold: float) -> None:
    needs_review = bool(
        result["is_oov"] or result.get("is_weak_match") or result["confidence"] < threshold
    )
    flag = (
        "OOV"
        if result["is_oov"]
        else ("1-Token" if result.get("is_weak_match") else ("Low Conf" if needs_review else "Auto"))
    )
    entry = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "question": result["question"],
        "topic": result["topic"],
        "confidence": f"{result['confidence']:.1%}",
        "status": flag,
    }
    st.session_state["history"].insert(0, entry)
    user = st.session_state.get("auth_user")
    if user:
        add_user_history(
            user_id=int(user["id"]),
            question=result["question"],
            topic=result["topic"],
            confidence=float(result["confidence"]),
            status=flag,
        )


def render_probability_bars(probabilities: dict[str, float], winner: str) -> None:
    ordered = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    rows_html = []
    for topic, prob in ordered:
        meta = TOPIC_META[topic]
        bar_color = meta["color"] if topic == winner else "#94A3B8"
        label_weight = "700" if topic == winner else "500"
        pct = round(prob * 100, 1)
        rows_html.append(
            f"""
            <div style="margin-bottom:0.62rem;">
                <div style="display:flex; justify-content:space-between; font-size:0.86rem; margin-bottom:0.22rem; color:#0B1220; font-weight:{label_weight};">
                    <span>{meta['icon']} {html.escape(topic)}</span>
                    <span>{pct:.1f}%</span>
                </div>
                <div style="height:10px; background:#E2E8F0; border-radius:999px; overflow:hidden;">
                    <div style="width:{max(pct, 1.5)}%; height:100%; background:{bar_color}; border-radius:999px; transition:width 0.25s ease;"></div>
                </div>
            </div>
            """
        )
    st.markdown("".join(rows_html), unsafe_allow_html=True)


def render_verdict_panel(result: dict, threshold: float) -> None:
    topic = result["topic"]
    confidence = result["confidence"]
    meta = TOPIC_META[topic]
    low_conf = confidence < threshold

    if result["is_oov"]:
        status_label = "OOV Warning · TA Review"
        status_bg, status_fg = "#FEF2F2", "#B91C1C"
        banner_kind = "error"
        banner_note = (
            "Zero known vocabulary terms matched — the classifier fell back solely to intercept bias."
        )
    elif result.get("is_weak_match"):
        status_label = "1-Token Match · TA Review"
        status_bg, status_fg = "#FFFBEB", "#B45309"
        banner_kind = "warning"
        banner_note = (
            "Only 1 vocabulary token matched, so that single word carries full L2-normalized weight."
        )
    elif low_conf:
        status_label = f"Below {int(threshold*100)}% · TA Review"
        status_bg, status_fg = "#FFFBEB", "#B45309"
        banner_kind = "warning"
        banner_note = (
            f"Top confidence ({confidence:.1%}) is below your {int(threshold*100)}% auto-route threshold."
        )
    else:
        status_label = "High Confidence · Auto-Routed"
        status_bg, status_fg = "#ECFDF5", "#047857"
        banner_kind = ""
        banner_note = ""

    st.markdown(
        f"""
        <div style="background:{meta['bg']}; border:1.5px solid {meta['border']}; border-left:6px solid {meta['color']};
                    border-radius:16px; padding:1.05rem 1.25rem; margin-bottom:0.85rem;">
            <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:0.5rem; margin-bottom:0.35rem;">
                <span style="font-size:0.72rem; font-weight:700; text-transform:uppercase; letter-spacing:0.06em; color:#475569;">
                    Live Routing Verdict
                </span>
                <span style="background:{status_bg}; color:{status_fg}; font-size:0.74rem; font-weight:700;
                             padding:0.2rem 0.65rem; border-radius:999px;">
                    {status_label}
                </span>
            </div>
            <div style="font-size:clamp(1.3rem, 2.8vw, 1.65rem); font-weight:800; color:#0B1220; line-height:1.2;">
                {meta['icon']} {html.escape(topic)}
                <span style="font-size:1rem; font-weight:700; color:{meta['color']}; margin-left:0.35rem;">
                    {confidence:.1%}
                </span>
            </div>
            <div style="font-size:0.86rem; color:#334155; margin-top:0.28rem;">
                {html.escape(meta['note'])}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if banner_kind == "error":
        st.error(banner_note)
    elif banner_kind == "warning":
        st.warning(banner_note)

    st.markdown("**Calibrated Probabilities**")
    render_probability_bars(result["probabilities"], topic)

    st.markdown(f"**Signal Terms ({result['matched_tokens']} matched)**")
    if result["top_features"]:
        chips = []
        for item in result["top_features"]:
            term = html.escape(item["term"])
            val = item["contribution"]
            if val >= 0:
                bg, fg, sign = "#DBEAFE", "#1E40AF", "+"
            else:
                bg, fg, sign = "#F1F5F9", "#475569", ""
            chips.append(
                f"<span style='display:inline-block; margin:0 0.32rem 0.38rem 0; padding:0.24rem 0.58rem; "
                f"border-radius:8px; background:{bg}; color:{fg}; font-size:0.8rem; font-weight:600;'>"
                f"{term} <span style='opacity:0.78;'>({sign}{val:.2f})</span></span>"
            )
        st.markdown("".join(chips), unsafe_allow_html=True)
        st.caption("Positive values push toward the winning topic; negative values pull away.")
    else:
        st.caption("No vocabulary terms matched — prediction used model intercept bias only.")


st.set_page_config(
    page_title="Consistency.AI — Doubt Router",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    h1, h2, h3, .hero-shell h1 {
        font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    }
    .block-container {
        max-width: min(1180px, 96vw);
        padding-top: clamp(0.85rem, 2.2vw, 1.5rem);
        padding-bottom: clamp(1.5rem, 4vw, 2.75rem);
        padding-left: clamp(0.75rem, 3vw, 1.5rem);
        padding-right: clamp(0.75rem, 3vw, 1.5rem);
    }
    .hero-shell {
        background: linear-gradient(128deg, #0B1220 0%, #173B85 55%, #2563EB 100%);
        color: #FFFFFF;
        padding: clamp(1.1rem, 3vw, 1.85rem) clamp(1.15rem, 3.5vw, 2rem);
        border-radius: clamp(14px, 2.5vw, 22px);
        margin-bottom: 1.15rem;
        box-shadow: 0 14px 32px rgba(11, 18, 32, 0.14);
        position: relative;
        overflow: hidden;
    }
    .hero-kicker {
        display: inline-block;
        background: rgba(79, 179, 240, 0.22);
        border: 1px solid rgba(79, 179, 240, 0.45);
        color: #BAE6FD;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        padding: 0.22rem 0.68rem;
        border-radius: 999px;
        margin-bottom: 0.55rem;
    }
    .hero-shell h1 {
        margin: 0 0 0.3rem 0;
        font-size: clamp(1.45rem, 3.8vw, 2.15rem);
        font-weight: 800;
        letter-spacing: -0.025em;
        line-height: 1.12;
        color: #FFFFFF;
    }
    .hero-shell p {
        margin: 0;
        font-size: clamp(0.88rem, 1.85vw, 1rem);
        color: rgba(255, 255, 255, 0.88);
        max-width: 72ch;
    }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
        gap: clamp(0.6rem, 1.6vw, 0.9rem);
        margin-bottom: 1.1rem;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #D8E1F2;
        border-radius: 14px;
        padding: clamp(0.75rem, 2vw, 1rem) clamp(0.85rem, 2vw, 1.15rem);
        min-width: 0;
        box-shadow: 0 2px 10px rgba(11, 18, 32, 0.04);
    }
    .kpi-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #475569;
    }
    .kpi-val {
        font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
        font-size: clamp(1.2rem, 2.6vw, 1.5rem);
        font-weight: 800;
        color: #0B1220;
        margin-top: 0.12rem;
        font-variant-numeric: tabular-nums;
    }
    .kpi-sub { font-size: 0.78rem; color: #64748B; }
    div[data-testid="stHorizontalBlock"] {
        align-items: stretch;
    }
    .err-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #DC2626;
        border-radius: 12px;
        padding: clamp(0.78rem, 2vw, 1rem) clamp(0.9rem, 2.2vw, 1.15rem);
        margin-bottom: 0.65rem;
        overflow-wrap: anywhere;
    }
    .footer-note {
        text-align: center;
        color: #64748B;
        font-size: 0.8rem;
        margin-top: 1.75rem;
        padding-top: 1rem;
        border-top: 1px solid #D8E1F2;
        overflow-wrap: anywhere;
    }
    div[data-testid="stTabs"] div[role="tablist"] {
        overflow-x: auto;
        overflow-y: hidden;
        flex-wrap: nowrap;
        -webkit-overflow-scrolling: touch;
        scrollbar-width: thin;
        gap: 0.25rem;
        border-bottom: 1px solid #D8E1F2;
    }
    div[data-testid="stTabs"] button[role="tab"] {
        font-weight: 600;
        font-size: clamp(0.84rem, 1.7vw, 0.95rem);
        white-space: nowrap;
        flex: 0 0 auto;
        padding-inline: clamp(0.65rem, 1.8vw, 1.1rem);
    }
    div.stButton > button {
        white-space: normal;
        overflow-wrap: anywhere;
        min-height: 52px;
        border-radius: 10px;
        font-weight: 500;
        text-align: left;
        justify-content: flex-start;
        line-height: 1.32;
    }
    div.stFormSubmitButton > button {
        min-height: 44px;
        border-radius: 10px;
        font-weight: 600;
    }
    @media (max-width: 720px) {
        .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        div[data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
    }
    @media (max-width: 400px) {
        .kpi-grid { grid-template-columns: 1fr; }
    }
    </style>
    <div class="hero-shell">
        <span class="hero-kicker">Consistency.AI &middot; Assignment A4</span>
        <h1>Doubt Router &amp; Triage Copilot</h1>
        <p>Routes student doubts across <strong>Python basics</strong>, <strong>DSA</strong>, and <strong>Aptitude</strong> with calibrated confidence, signal-word explainability, OOV/1-token review flags, and honest held-out evaluation.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

metrics = load_metrics()
dataset_df = load_dataset()

if metrics:
    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Balanced Dataset</div>
                <div class="kpi-val">{metrics['dataset_size']} doubts</div>
                <div class="kpi-sub">40 per topic (Python · DSA · Apt)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Held-Out Test Acc.</div>
                <div class="kpi-val">{metrics['test_accuracy']:.1%}</div>
                <div class="kpi-sub">{round(metrics['test_accuracy']*metrics['test_size'])}/{metrics['test_size']} correct (25% split)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">5-Fold CV (LogReg)</div>
                <div class="kpi-val">{metrics['cv_5fold_logreg_mean']:.1%}</div>
                <div class="kpi-sub">&plusmn; {metrics['cv_5fold_logreg_std']:.1%} vs {metrics['cv_5fold_mnb_mean']:.1%} NB</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Honest Error Cases</div>
                <div class="kpi-val">{len(metrics['test_errors'])} analyzed</div>
                <div class="kpi-sub">1-token &amp; vocab overlap</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

if "doubt_input" not in st.session_state:
    st.session_state["doubt_input"] = STANDARD_SAMPLES[0][1]
if "last_result" not in st.session_state:
    st.session_state["last_result"] = explain_prediction(STANDARD_SAMPLES[0][1])
if "history" not in st.session_state:
    st.session_state["history"] = []
if "batch_text_input" not in st.session_state:
    st.session_state["batch_text_input"] = MIXED_BATCH_TEXT
if "threshold_slider" not in st.session_state:
    st.session_state["threshold_slider"] = LOW_CONFIDENCE_THRESHOLD
if "auth_user" not in st.session_state:
    st.session_state["auth_user"] = None
if "auth_error" not in st.session_state:
    st.session_state["auth_error"] = ""
if "auth_notice" not in st.session_state:
    st.session_state["auth_notice"] = ""


def sign_out_user() -> None:
    st.session_state["auth_user"] = None
    st.session_state["history"] = []
    st.session_state["threshold_slider"] = LOW_CONFIDENCE_THRESHOLD
    st.session_state["auth_error"] = ""
    st.session_state["auth_notice"] = "Signed out."


def handle_login_submit() -> None:
    st.session_state["auth_error"] = ""
    st.session_state["auth_notice"] = ""
    try:
        u = authenticate_user(
            st.session_state.get("a4_l_email", ""),
            st.session_state.get("a4_l_pass", ""),
        )
        st.session_state["auth_user"] = u
        st.session_state["threshold_slider"] = float(u["threshold"])
        st.session_state["history"] = get_user_history(int(u["id"]))
        st.session_state["auth_notice"] = f"Signed in as {u['name']}."
    except ValueError as exc:
        st.session_state["auth_error"] = str(exc)


def handle_register_submit() -> None:
    st.session_state["auth_error"] = ""
    st.session_state["auth_notice"] = ""
    try:
        u = register_user(
            st.session_state.get("a4_r_name", ""),
            st.session_state.get("a4_r_email", ""),
            st.session_state.get("a4_r_pass", ""),
        )
        st.session_state["auth_user"] = u
        st.session_state["threshold_slider"] = float(u["threshold"])
        st.session_state["history"] = []
        st.session_state["auth_notice"] = f"Account created and signed in as {u['name']}."
    except ValueError as exc:
        st.session_state["auth_error"] = str(exc)


def select_sample(sample_text: str) -> None:
    """Update textarea and verdict before widget instantiation on button click."""
    st.session_state["doubt_input"] = sample_text
    res = explain_prediction(sample_text)
    st.session_state["last_result"] = res
    record_history(res, float(st.session_state.get("threshold_slider", LOW_CONFIDENCE_THRESHOLD)))


def load_batch_preset(preset_text: str) -> None:
    """Update batch textarea via callback before widget instantiation."""
    st.session_state["batch_text_input"] = preset_text


# ---------------- ACCOUNT STATUS BAR ----------------
auth_user = st.session_state.get("auth_user")
if auth_user:
    bar_left, bar_right = st.columns([3.6, 1], vertical_alignment="center")
    with bar_left:
        st.markdown(
            f"""
            <div style="background:#FFFFFF; border:1px solid #BFDBFE; border-left:4px solid #2563EB;
                        border-radius:12px; padding:0.7rem 1.05rem; font-size:0.88rem; color:#0B1220;
                        display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:0.5rem;">
                <span><strong>Signed in as {html.escape(auth_user['name'])}</strong>
                <span style="color:#64748B;">({html.escape(auth_user['email'])})</span></span>
                <span style="background:#ECFDF5; color:#047857; font-size:0.74rem; font-weight:700;
                             padding:0.18rem 0.6rem; border-radius:999px;">SQLite Synced</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with bar_right:
        st.button("Sign out", key="btn_signout", width="stretch", on_click=sign_out_user)
else:
    st.markdown(
        """
        <div style="background:#FFFFFF; border:1px solid #D8E1F2; border-radius:12px;
                    padding:0.7rem 1.05rem; font-size:0.88rem; color:#475569; width:100%;
                    display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:0.5rem;
                    margin-bottom:0.6rem;">
            <span><strong style="color:#0B1220;">Open Workspace</strong> &middot;
            Try routing immediately or open the <strong>🔐 Account</strong> tab to sign in and persist your triage log.</span>
            <span style="background:#EFF6FF; color:#2563EB; font-size:0.74rem; font-weight:700;
                         padding:0.18rem 0.62rem; border-radius:999px;">PBKDF2-SHA256 Auth</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

tab_router, tab_batch, tab_eval, tab_data, tab_account = st.tabs(
    ["🧭 Live Router", "📦 Batch Router", "📊 Model Evaluation", "🗂️ Dataset Explorer", "🔐 Account"]
)

# ---------------- TAB 1: LIVE ROUTER ----------------
with tab_router:
    left_pane, right_pane = st.columns([1.05, 1], gap="large")

    with left_pane:
        with st.container(border=True):
            st.markdown("##### Doubt Composer")
            threshold = st.slider(
                "Auto-route confidence threshold",
                min_value=0.40,
                max_value=0.85,
                step=0.05,
                format="%.2f",
                key="threshold_slider",
                help="Predictions below this confidence (or matching <= 1 token) are flagged for TA review.",
            )
            if auth_user and abs(float(threshold) - float(auth_user["threshold"])) > 1e-6:
                save_user_threshold(int(auth_user["id"]), float(threshold))
                auth_user["threshold"] = float(threshold)

            with st.form("route_form", clear_on_submit=False):
                question = st.text_area(
                    "Enter a student's question",
                    key="doubt_input",
                    height=105,
                    placeholder="e.g. When should I use a hash map instead of nested loops?",
                )
                btn_col, clear_col = st.columns([2.5, 1])
                submitted = btn_col.form_submit_button("Route Question", type="primary", width="stretch")
                cleared = clear_col.form_submit_button("Clear Log", width="stretch")

            if cleared:
                st.session_state["history"] = []
                if auth_user:
                    clear_user_history(int(auth_user["id"]))
                st.toast("Triage log cleared.")

            if submitted:
                cleaned = question.strip()
                if not cleaned:
                    st.warning("Please enter a non-empty student question.")
                else:
                    res = explain_prediction(cleaned)
                    st.session_state["last_result"] = res
                    record_history(res, threshold)

            st.markdown("###### Quick-Pick Standard & Edge Samples")
            s_col1, s_col2 = st.columns(2)
            with s_col1:
                st.caption("Clear topic prompts")
                for tag, sample in STANDARD_SAMPLES:
                    st.button(
                        f"[{tag}] {sample}",
                        key=f"std_{tag}",
                        width="stretch",
                        on_click=select_sample,
                        args=(sample,),
                    )
            with s_col2:
                st.caption("Failure-mode tests")
                for tag, sample in TRICKY_SAMPLES:
                    st.button(
                        f"[{tag}] {sample}",
                        key=f"trk_{tag}",
                        width="stretch",
                        on_click=select_sample,
                        args=(sample,),
                    )

    with right_pane:
        with st.container(border=True):
            if st.session_state.get("last_result"):
                render_verdict_panel(st.session_state["last_result"], threshold)

    # Three Course Category Reference Cards (Blueprint Page 4)
    st.markdown(
        """
        <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:0.75rem; margin:0.65rem 0 0.85rem;">
            <div style="background:#FFFFFF; border:1px solid #BFDBFE; border-top:3px solid #2563EB; border-radius:12px; padding:0.85rem 1rem;">
                <div style="font-weight:700; color:#0B1220; font-size:0.94rem;">🐍 Python basics</div>
                <div style="font-size:0.82rem; color:#475569; margin-top:0.2rem;">Syntax, variables, loops, functions, lists, dicts, OOP, file I/O &amp; debugging.</div>
            </div>
            <div style="background:#FFFFFF; border:1px solid #BAE6FD; border-top:3px solid #0284C7; border-radius:12px; padding:0.85rem 1rem;">
                <div style="font-weight:700; color:#0B1220; font-size:0.94rem;">🧩 DSA</div>
                <div style="font-size:0.82rem; color:#475569; margin-top:0.2rem;">Arrays, linked lists, trees, graphs, sorting, hashing, DP &amp; Big-O analysis.</div>
            </div>
            <div style="background:#FFFFFF; border:1px solid #99F6E4; border-top:3px solid #0F766E; border-radius:12px; padding:0.85rem 1rem;">
                <div style="font-weight:700; color:#0B1220; font-size:0.94rem;">📐 Aptitude</div>
                <div style="font-size:0.82rem; color:#475569; margin-top:0.2rem;">Percentages, time &amp; speed, probability, permutations, series &amp; logic puzzles.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state["history"]:
        with st.expander(f"Session Triage Log ({len(st.session_state['history'])} routed)", expanded=False):
            hist_df = pd.DataFrame(st.session_state["history"][:20])
            st.dataframe(hist_df, width="stretch", hide_index=True)

# ---------------- TAB 2: BATCH ROUTER ----------------
with tab_batch:
    with st.container(border=True):
        st.markdown("##### Bulk Route Student Doubts")
        st.caption("Load a preset, paste one question per line, or upload a CSV containing a `question` column.")

        p1, p2, _ = st.columns([1, 1, 1.5])
        p1.button("Load Mixed Batch", width="stretch", on_click=load_batch_preset, args=(MIXED_BATCH_TEXT,))
        p2.button("Load Edge-Case Batch", width="stretch", on_click=load_batch_preset, args=(EDGE_BATCH_TEXT,))

        uploaded_csv = st.file_uploader("Upload CSV (optional)", type=["csv"])
        batch_text = st.text_area(
            "Student questions (one per line)",
            key="batch_text_input",
            height=135,
        )

        if st.button("Run Batch Router", type="primary"):
            questions_list: list[str] = []
            if uploaded_csv is not None:
                try:
                    up_df = pd.read_csv(uploaded_csv)
                    if "question" not in up_df.columns:
                        st.error("Uploaded CSV must contain a `question` column.")
                    else:
                        questions_list = up_df["question"].dropna().astype(str).tolist()
                except Exception as exc:
                    st.error(f"Could not read CSV: {exc}")
            else:
                questions_list = [line.strip() for line in batch_text.splitlines() if line.strip()]

            if questions_list:
                batch_results = route_batch(questions_list)
                res_df = pd.DataFrame(batch_results)

                b1, b2, b3, b4 = st.columns(4)
                counts = res_df["topic"].value_counts().to_dict()
                flagged = int((res_df["status"] != "Auto-Routed").sum())
                b1.metric("Total Routed", len(res_df))
                b2.metric("Python basics", counts.get("Python basics", 0))
                b3.metric("DSA / Aptitude", f"{counts.get('DSA', 0)} / {counts.get('Aptitude', 0)}")
                b4.metric("Flagged for TA", flagged)

                st.dataframe(
                    res_df.assign(confidence=res_df["confidence"].map(lambda v: f"{v:.1%}")),
                    width="stretch",
                    hide_index=True,
                )
                st.download_button(
                    "Download routed_doubts.csv",
                    data=res_df.to_csv(index=False).encode("utf-8"),
                    file_name="routed_doubts.csv",
                    mime="text/csv",
                )

# ---------------- TAB 3: MODEL EVALUATION ----------------
with tab_eval:
    if not metrics:
        st.warning("Run `python train.py` to generate evaluation metrics and confusion matrix.")
    else:
        ev_left, ev_right = st.columns([1, 1.15], gap="large")
        with ev_left:
            st.markdown("##### Confusion Matrix (Held-Out Test Split)")
            if CM_PATH.exists():
                st.image(
                    str(CM_PATH),
                    caption="30 stratified held-out doubts (10 per topic). Rows = Actual, Cols = Predicted.",
                    width="stretch",
                )
        with ev_right:
            st.markdown("##### Per-Class Metrics (Held-Out Split)")
            cr = metrics["classification_report"]
            rows = []
            for label in metrics["confusion_matrix_labels"] + ["macro avg"]:
                entry = cr[label]
                rows.append(
                    {
                        "Topic": label,
                        "Precision": f"{entry['precision']:.2%}",
                        "Recall": f"{entry['recall']:.2%}",
                        "F1-Score": f"{entry['f1-score']:.2%}",
                        "Support": int(entry["support"]),
                    }
                )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

            st.markdown("##### 5-Fold CV Accuracy per Fold")
            fold_df = pd.DataFrame(
                {
                    "Fold": [f"Fold {i+1}" for i in range(len(metrics["cv_5fold_logreg_scores"]))],
                    "Accuracy": metrics["cv_5fold_logreg_scores"],
                }
            ).set_index("Fold")
            st.bar_chart(fold_df, color="#2563EB", height=180)
            st.caption(
                f"5-fold CV comparison — LogReg: **{metrics['cv_5fold_logreg_mean']:.2%} ± {metrics['cv_5fold_logreg_std']:.2%}** | "
                f"MultinomialNB: **{metrics['cv_5fold_mnb_mean']:.2%} ± {metrics['cv_5fold_mnb_std']:.2%}**"
            )

        st.markdown("---")
        st.markdown(f"##### Honest Error Analysis ({len(metrics['test_errors'])} Held-Out Mistakes)")
        st.caption(
            "Every error below is taken directly from the untouched 25% held-out test split."
        )
        for err in metrics["test_errors"]:
            title, reason = ERROR_REASONS.get(
                err["question"],
                ("Lexical overlap / small-corpus ambiguity", "Limited training vocabulary caused misrouting."),
            )
            probs = err["probabilities"]
            prob_str = " · ".join(f"{k}: {v:.1%}" for k, v in probs.items())
            st.markdown(
                f"""
                <div class="err-card">
                    <div style="display:flex; flex-wrap:wrap; justify-content:space-between; gap:0.4rem; margin-bottom:0.28rem;">
                        <strong style="color:#0B1220; font-size:0.95rem;">{html.escape(title)}</strong>
                        <span style="font-size:0.8rem; font-weight:700; color:#B91C1C;">
                            Actual: {html.escape(err['actual'])} &rarr; Predicted: {html.escape(err['predicted'])}
                        </span>
                    </div>
                    <div style="font-size:0.92rem; color:#1E293B; margin-bottom:0.25rem;">
                        &ldquo;{html.escape(err['question'])}&rdquo;
                    </div>
                    <div style="font-size:0.84rem; color:#475569; margin-bottom:0.2rem;">{html.escape(reason)}</div>
                    <div style="font-size:0.78rem; color:#64748B;">Probabilities: {html.escape(prob_str)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# ---------------- TAB 4: DATASET EXPLORER ----------------
with tab_data:
    f1, f2, f3 = st.columns([1.2, 2, 1])
    selected_topic = f1.selectbox("Filter by topic", ["All topics", "Python basics", "DSA", "Aptitude"])
    search_query = f2.text_input("Search questions", placeholder="e.g. palindrome, BFS, probability")
    f3.download_button(
        "Download CSV",
        data=dataset_df.to_csv(index=False).encode("utf-8"),
        file_name="student_doubts.csv",
        mime="text/csv",
        width="stretch",
    )

    filtered = dataset_df.copy()
    if selected_topic != "All topics":
        filtered = filtered[filtered["topic"] == selected_topic]
    if search_query.strip():
        filtered = filtered[filtered["question"].str.contains(search_query.strip(), case=False, na=False)]

    avg_words = (
        round(float(filtered["question"].str.split().str.len().mean()), 1) if len(filtered) else 0.0
    )
    st.caption(
        f"Showing **{len(filtered)}** of **{len(dataset_df)}** questions · Average length: **{avg_words} words**."
    )
    st.dataframe(filtered, width="stretch", hide_index=True, height=340)

    with st.expander("Use `route(question)` directly in Python"):
        st.code(
            'from router import route, explain_prediction\n\n'
            'topic = route("How do I reverse a linked list iteratively?")\n'
            'print(topic)  # -> "DSA"\n\n'
            'details = explain_prediction("How many diagonals does a regular octagon have?")\n'
            'print(details["is_weak_match"], details["needs_review"])  # -> True True',
            language="python",
        )

# ---------------- TAB 5: ACCOUNT ----------------
with tab_account:
    if st.session_state.get("auth_error"):
        st.error(st.session_state["auth_error"])
    if st.session_state.get("auth_notice"):
        st.success(st.session_state["auth_notice"])

    current_user = st.session_state.get("auth_user")
    if current_user:
        with st.container(border=True):
            st.markdown(f"##### Account Profile &middot; {html.escape(current_user['name'])}")
            st.write(f"**Email:** `{current_user['email']}`")
            st.write(f"**Saved Confidence Threshold:** `{float(st.session_state['threshold_slider']):.0%}`")
            st.write(f"**Saved Triage Records:** `{len(st.session_state['history'])}`")
            st.button("Sign out", key="btn_tab_signout", type="primary", on_click=sign_out_user)
    else:
        col_login, col_reg = st.columns(2, gap="large")
        with col_login:
            with st.container(border=True):
                st.markdown("##### Sign In")
                with st.form("a4_login_form"):
                    st.text_input("Email address", key="a4_l_email", placeholder="you@college.edu")
                    st.text_input("Password", type="password", key="a4_l_pass")
                    st.form_submit_button(
                        "Sign In",
                        type="primary",
                        width="stretch",
                        on_click=handle_login_submit,
                    )
        with col_reg:
            with st.container(border=True):
                st.markdown("##### Create Account")
                with st.form("a4_register_form"):
                    st.text_input("Full name", key="a4_r_name", placeholder="Ananya Sharma")
                    st.text_input("Email address", key="a4_r_email", placeholder="ananya@college.edu")
                    st.text_input(
                        "Password (6+ characters)",
                        type="password",
                        key="a4_r_pass",
                        help="Hashed with PBKDF2-HMAC-SHA256 + 16-byte random salt.",
                    )
                    st.form_submit_button(
                        "Create Account",
                        type="primary",
                        width="stretch",
                        on_click=handle_register_submit,
                    )

st.markdown(
    """
    <div class="footer-note">
        TF-IDF (1–2 n-grams, sublinear TF) + Logistic Regression &middot;
        Low-confidence &amp; 1-token matches flagged for TA review &middot;
        Built with assistance from Antigravity for UI styling and scaffolding.
    </div>
    """,
    unsafe_allow_html=True,
)
