"""Train and evaluate the Consistency.AI doubt router classifier."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "student_doubts.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "doubt_router_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
CM_PATH = ARTIFACTS_DIR / "confusion_matrix.png"

TOPICS = ["Python basics", "DSA", "Aptitude"]


def build_pipeline(C: float = 2.0) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=1,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def plot_confusion_matrix(cm: np.ndarray, labels: list[str], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=160)
    fig.patch.set_facecolor("#F2F5FD")
    ax.set_facecolor("#FFFFFF")

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=9, colors="#0B1220")

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted Topic",
        ylabel="Actual Topic",
        title="Doubt Router Confusion Matrix (Held-Out Test Split)",
    )
    ax.title.set_color("#0B1220")
    ax.title.set_fontweight("bold")
    ax.xaxis.label.set_color("#0B1220")
    ax.yaxis.label.set_color("#0B1220")
    ax.tick_params(colors="#0B1220", labelsize=9.5)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            ax.text(
                j,
                i,
                f"{val}",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color="white" if val > thresh else "#0B1220",
            )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    df["question"] = df["question"].astype(str).str.strip()
    df["topic"] = df["topic"].astype(str).str.strip()

    X_train, X_test, y_train, y_test = train_test_split(
        df["question"],
        df["topic"],
        test_size=0.25,
        stratify=df["topic"],
        random_state=42,
    )

    pipeline = build_pipeline(C=2.0)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)
    classes = list(pipeline.classes_)

    test_acc = float(accuracy_score(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred, labels=TOPICS)
    report = classification_report(
        y_test, y_pred, labels=TOPICS, output_dict=True, zero_division=0
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lr_cv_scores = cross_val_score(build_pipeline(C=2.0), df["question"], df["topic"], cv=cv)

    nb_pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            ("clf", MultinomialNB(alpha=0.5)),
        ]
    )
    nb_cv_scores = cross_val_score(nb_pipeline, df["question"], df["topic"], cv=cv)

    # Collect held-out test mistakes
    test_errors = []
    for q, actual, pred, probs in zip(X_test, y_test, y_pred, y_proba):
        if actual != pred:
            prob_map = {cls: round(float(p), 3) for cls, p in zip(classes, probs)}
            test_errors.append(
                {
                    "question": q,
                    "actual": actual,
                    "predicted": pred,
                    "probabilities": prob_map,
                }
            )

    # Collect out-of-fold CV mistakes so error analysis covers the full dataset honestly
    cv_errors = []
    for train_idx, val_idx in cv.split(df["question"], df["topic"]):
        fold_model = build_pipeline(C=2.0)
        fold_model.fit(df["question"].iloc[train_idx], df["topic"].iloc[train_idx])
        fold_preds = fold_model.predict(df["question"].iloc[val_idx])
        fold_probas = fold_model.predict_proba(df["question"].iloc[val_idx])
        fold_classes = list(fold_model.classes_)
        for idx, pred, probs in zip(val_idx, fold_preds, fold_probas):
            actual = df["topic"].iloc[idx]
            if actual != pred:
                prob_map = {cls: round(float(p), 3) for cls, p in zip(fold_classes, probs)}
                cv_errors.append(
                    {
                        "question": df["question"].iloc[idx],
                        "actual": actual,
                        "predicted": pred,
                        "probabilities": prob_map,
                    }
                )

    plot_confusion_matrix(cm, TOPICS, CM_PATH)
    joblib.dump(pipeline, MODEL_PATH)

    metrics = {
        "dataset_size": int(len(df)),
        "class_distribution": {k: int(v) for k, v in df["topic"].value_counts().to_dict().items()},
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "test_accuracy": round(test_acc, 4),
        "cv_5fold_logreg_mean": round(float(lr_cv_scores.mean()), 4),
        "cv_5fold_logreg_std": round(float(lr_cv_scores.std()), 4),
        "cv_5fold_logreg_scores": [round(float(s), 4) for s in lr_cv_scores],
        "cv_5fold_mnb_mean": round(float(nb_cv_scores.mean()), 4),
        "cv_5fold_mnb_std": round(float(nb_cv_scores.std()), 4),
        "confusion_matrix_labels": TOPICS,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "test_errors": test_errors,
        "cv_error_count": len(cv_errors),
        "cv_errors": cv_errors,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Dataset size: {len(df)} ({df['topic'].value_counts().to_dict()})")
    print(f"Train/Test split: {len(X_train)} / {len(X_test)}")
    print(f"Held-out Test Accuracy: {test_acc:.4f} ({int((y_test == y_pred).sum())}/{len(y_test)})")
    print(f"5-fold CV (LogReg): {lr_cv_scores.mean():.4f} +/- {lr_cv_scores.std():.4f}")
    print(f"5-fold CV (MultinomialNB): {nb_cv_scores.mean():.4f} +/- {nb_cv_scores.std():.4f}")
    print("\nConfusion Matrix (rows=actual, cols=predicted):", TOPICS)
    print(cm)
    print(f"\nHeld-out test errors ({len(test_errors)}):")
    for err in test_errors:
        print(f"  - [{err['actual']} -> {err['predicted']}] {err['question']} | {err['probabilities']}")
    print(f"\n5-fold CV total errors ({len(cv_errors)}/{len(df)}):")
    for err in cv_errors:
        print(f"  - [{err['actual']} -> {err['predicted']}] {err['question']} | {err['probabilities']}")


if __name__ == "__main__":
    main()
