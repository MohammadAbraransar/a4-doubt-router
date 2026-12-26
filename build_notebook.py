"""Build and genuinely execute the Jupyter/Colab notebook for Assignment A4."""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent
CM_PATH = ROOT / "artifacts" / "confusion_matrix.png"
NB_PATH = ROOT / "doubt_router.ipynb"


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.splitlines()],
    }


def code_cell(source: str, ns: dict, exec_count: int, image_path: Path | None = None) -> dict:
    exec_src = source.replace("plt.show()", "plt.close()")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(exec_src, f"cell_{exec_count}", "exec"), ns)
    out_text = buf.getvalue()

    outputs: list[dict] = []
    if out_text:
        outputs.append(
            {
                "name": "stdout",
                "output_type": "stream",
                "text": [line + "\n" for line in out_text.splitlines()],
            }
        )
    if image_path is not None and image_path.exists():
        b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        outputs.append(
            {
                "data": {
                    "image/png": b64,
                    "text/plain": ["<Figure size 1024x832 with 2 Axes>"],
                },
                "metadata": {},
                "output_type": "display_data",
            }
        )

    return {
        "cell_type": "code",
        "execution_count": exec_count,
        "metadata": {},
        "outputs": outputs,
        "source": [line + "\n" for line in source.splitlines()],
    }


def main() -> None:
    os.chdir(ROOT)
    ns: dict = {"__name__": "__main__"}

    cells = [
        md_cell(
            "# Consistency.AI — Doubt Router (Assignment A4)\n\n"
            "Reads a student's question and routes it into one of three course topics: "
            "**Python basics**, **DSA**, or **Aptitude**.\n\n"
            "- **Dataset:** 120 handcrafted, balanced questions (`40` per topic) in `data/student_doubts.csv`\n"
            "- **Model:** `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` + `LogisticRegression(C=2.0)`\n"
            "- **Baseline comparison:** 5-fold stratified cross-validation vs `MultinomialNB`\n"
            "- **Colab ready:** Upload `data/student_doubts.csv` (or clone the repo) and run all cells top-to-bottom."
        ),
        code_cell(
            "import os\n"
            "from pathlib import Path\n"
            "import joblib\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score\n"
            "from sklearn.feature_extraction.text import TfidfVectorizer\n"
            "from sklearn.linear_model import LogisticRegression\n"
            "from sklearn.naive_bayes import MultinomialNB\n"
            "from sklearn.pipeline import Pipeline\n"
            "from sklearn.metrics import accuracy_score, classification_report, confusion_matrix\n\n"
            "DATA_PATH = Path('data/student_doubts.csv')\n"
            "if not DATA_PATH.exists():\n"
            "    DATA_PATH = Path('student_doubts.csv')\n\n"
            "df = pd.read_csv(DATA_PATH)\n"
            "print('Shape:', df.shape)\n"
            "print('Missing values:', df.isna().sum().to_dict())\n"
            "print('Duplicate questions:', int(df['question'].duplicated().sum()))\n"
            "print('\\nClass distribution:')\n"
            "print(df['topic'].value_counts())\n",
            ns,
            1,
        ),
        md_cell(
            "## 1. Stratified Train/Test Split & Model Training\n\n"
            "We keep a **25% stratified held-out test set** (`30` questions, `10` per topic) "
            "completely untouched during vectorization and training by wrapping `TfidfVectorizer` "
            "inside a scikit-learn `Pipeline`."
        ),
        code_cell(
            "TOPICS = ['Python basics', 'DSA', 'Aptitude']\n\n"
            "X_train, X_test, y_train, y_test = train_test_split(\n"
            "    df['question'], df['topic'],\n"
            "    test_size=0.25, stratify=df['topic'], random_state=42\n"
            ")\n\n"
            "pipeline = Pipeline([\n"
            "    ('tfidf', TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 2), sublinear_tf=True)),\n"
            "    ('clf', LogisticRegression(C=2.0, max_iter=1000, random_state=42)),\n"
            "])\n\n"
            "pipeline.fit(X_train, y_train)\n"
            "y_pred = pipeline.predict(X_test)\n"
            "y_proba = pipeline.predict_proba(X_test)\n\n"
            "print(f'Train size: {len(X_train)} | Test size: {len(X_test)}')\n"
            "print(f'Held-out Test Accuracy: {accuracy_score(y_test, y_pred):.4f} ({(y_test == y_pred).sum()}/{len(y_test)})')\n",
            ns,
            2,
        ),
        md_cell(
            "## 2. Cross-Validation Baseline Comparison\n\n"
            "With 120 questions, a single 30-sample split has sampling variance. "
            "We also check **5-fold stratified cross-validation** and compare `LogisticRegression` against `MultinomialNB`."
        ),
        code_cell(
            "cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\n"
            "nb_pipeline = Pipeline([\n"
            "    ('tfidf', TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 2), sublinear_tf=True)),\n"
            "    ('clf', MultinomialNB(alpha=0.5)),\n"
            "])\n\n"
            "lr_scores = cross_val_score(pipeline, df['question'], df['topic'], cv=cv)\n"
            "nb_scores = cross_val_score(nb_pipeline, df['question'], df['topic'], cv=cv)\n\n"
            "print(f'Logistic Regression 5-fold CV: {lr_scores.mean():.4f} +/- {lr_scores.std():.4f}')\n"
            "print(f'Per-fold scores: {[round(float(s), 4) for s in lr_scores]}')\n"
            "print(f'Multinomial NB     5-fold CV: {nb_scores.mean():.4f} +/- {nb_scores.std():.4f}')\n",
            ns,
            3,
        ),
        md_cell("## 3. Classification Report & Confusion Matrix (Held-Out Test Split)"),
        code_cell(
            "print(classification_report(y_test, y_pred, labels=TOPICS, zero_division=0))\n"
            "cm = confusion_matrix(y_test, y_pred, labels=TOPICS)\n\n"
            "fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=160)\n"
            "fig.patch.set_facecolor('#F2F5FD')\n"
            "im = ax.imshow(cm, interpolation='nearest', cmap='Blues')\n"
            "fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)\n"
            "ax.set(\n"
            "    xticks=np.arange(len(TOPICS)), yticks=np.arange(len(TOPICS)),\n"
            "    xticklabels=TOPICS, yticklabels=TOPICS,\n"
            "    xlabel='Predicted Topic', ylabel='Actual Topic',\n"
            "    title='Doubt Router Confusion Matrix (Held-Out Test Split)'\n"
            ")\n"
            "thresh = cm.max() / 2.0\n"
            "for i in range(cm.shape[0]):\n"
            "    for j in range(cm.shape[1]):\n"
            "        ax.text(j, i, str(cm[i, j]), ha='center', va='center',\n"
            "                color='white' if cm[i, j] > thresh else '#0B1220', fontweight='bold', fontsize=12)\n"
            "plt.tight_layout()\n"
            "os.makedirs('artifacts', exist_ok=True)\n"
            "fig.savefig('artifacts/confusion_matrix.png', bbox_inches='tight', facecolor=fig.get_facecolor())\n"
            "plt.show()\n",
            ns,
            4,
            image_path=CM_PATH,
        ),
        md_cell(
            "## 4. Honest Error Analysis — Mistakes on the Held-Out Test Split\n\n"
            "All 5 test-set errors reveal concrete failure modes of a pure bag-of-words TF-IDF model:"
        ),
        code_cell(
            "classes = list(pipeline.classes_)\n"
            "for q, actual, pred, probs in zip(X_test, y_test, y_pred, y_proba):\n"
            "    if actual != pred:\n"
            "        prob_map = {c: round(float(p), 3) for c, p in zip(classes, probs)}\n"
            "        print(f'Actual: {actual} | Predicted: {pred}')\n"
            "        print(f'  Question: {q}')\n"
            "        print(f'  Probabilities: {prob_map}')\n",
            ns,
            5,
        ),
        md_cell(
            "### Why did the model get these wrong?\n\n"
            "1. **Single filler-word match `\"does\"` (two Aptitude errors):** Both\n"
            "   *\"Statements: All pens are books...\"* (syllogism) and *\"How many diagonals does a regular octagon have?\"*\n"
            "   (geometry) share **zero domain words** with the 90-question training set — only the verb `\"does\"` (which\n"
            "   scikit-learn's `ENGLISH_STOP_WORDS` keeps). After L2 normalization, `\"does\"` gets weight `1.0` and pushes\n"
            "   both identically to `Python basics` (`0.630`), because *\"Why does...\"* / *\"What does...\"* dominate Python doubts.\n"
            "2. **Polysemous word `\"code\"`:** *\"In a certain code, CAT is written as DBU. How is DOG written in that code?\"*\n"
            "   (Actual: `Aptitude`, Predicted: `Python basics`, `0.389` vs `0.319`). In our training set `\"code\"` appears\n"
            "   in Python questions, so TF-IDF confuses a coding-decoding reasoning puzzle with programming.\n"
            "3. **Shared Python/DSA vocabulary:** *\"How do I join a list of words into one string separated by commas?\"*\n"
            "   (Actual: `Python basics`, Predicted: `DSA`, `0.416` vs `0.393`). Tokens like `\"list\"` and `\"string\"` dominate\n"
            "   DSA questions (`linked list`, `permutations of a string`), tipping a near-tie toward DSA.\n"
            "4. **Sparse Python-specific token:** *\"How do I format floating point numbers to two decimal places using an f-string?\"*\n"
            "   (Actual: `Python basics`, Predicted: `DSA`, `0.409` vs `0.270`). `\"string\"` and `\"using\"` pull toward DSA\n"
            "   while `\"floating\"`, `\"decimal\"`, and `\"f-string\"` are rare/unseen in the small training split.\n\n"
            "**Takeaway:** Dense semantic embeddings (e.g., `sentence-transformers`), a **confidence / 1-token fallback** to TA review,\n"
            "and more diverse training examples (especially geometry, syllogisms, and coding-decoding puzzles) directly address these failure modes."
        ),
        md_cell("## 5. Reusable `route(question) -> topic` Function (5 Manual Examples)"),
        code_cell(
            "def route(question: str) -> str:\n"
            "    \"\"\"Route a student question to 'Python basics', 'DSA', or 'Aptitude'.\"\"\"\n"
            "    if not isinstance(question, str) or not question.strip():\n"
            "        raise ValueError('Please provide a non-empty question string.')\n"
            "    return str(pipeline.predict([question.strip()])[0])\n\n"
            "demo_questions = [\n"
            "    'How do I iterate over a dictionary in Python?',\n"
            "    'How does sliding window optimize maximum sum subarray of size k?',\n"
            "    'A pipe fills a tank in 6 hours. What fraction is filled in 2 hours?',\n"
            "    'What is the difference between a tuple and a list?',\n"
            "    'Why do I get a KeyError when accessing a missing dictionary entry?',\n"
            "]\n"
            "for q in demo_questions:\n"
            "    probs = pipeline.predict_proba([q])[0]\n"
            "    conf = float(probs.max())\n"
            "    flag = '  [LOW CONF -> TA review]' if conf < 0.55 else ''\n"
            "    print(f'{route(q):<14} ({conf:.1%}) | {q}{flag}')\n",
            ns,
            6,
        ),
        md_cell(
            "## 6. Save Trained Model Artifact\n\n"
            "Persists the fitted pipeline for `router.py` and the Streamlit app (`app.py`)."
        ),
        code_cell(
            "os.makedirs('artifacts', exist_ok=True)\n"
            "joblib.dump(pipeline, 'artifacts/doubt_router_model.joblib')\n"
            "print('Saved model to artifacts/doubt_router_model.joblib')\n",
            ns,
            7,
        ),
        md_cell(
            "## 7. Limitations & Next Improvements\n\n"
            "1. **Small lexical corpus (120 questions):** Unseen terms (geometry, syllogisms, rare Python keywords) "
            "can leave only filler words like `\"does\"` matched.\n"
            "2. **Confidence & 1-token TA escalation:** Production routing should escalate questions with `matched_tokens <= 1` "
            "or max probability `< 0.55` to human review.\n"
            "3. **Semantic embeddings:** Blending or replacing TF-IDF with sentence embeddings (e.g., `all-MiniLM-L6-v2`) "
            "handles paraphrases and polysemy (`\"code\"`) far better.\n"
            "4. **Multi-label support:** Genuine bridge doubts (e.g., *\"Implementing BFS using a Python deque\"*) belong to "
            "both Python basics and DSA."
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.13",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    NB_PATH.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Executed and wrote {NB_PATH} ({len(cells)} cells, 100% live outputs)")


if __name__ == "__main__":
    main()
