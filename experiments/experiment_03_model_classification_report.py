"""
Experiment 03 — Confusion Matrix and Classification Report

Generates thesis-ready classification evaluation using the trained
Random Forest model and the held-out test set (S3, S6, S8).

Outputs:
  results/metrics/experiment_03_classification_report.txt
  results/metrics/experiment_03_classification_metrics.json
  results/figures/experiment_03_confusion_matrix.png
  results/figures/experiment_03_normalized_confusion_matrix.png
"""

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment_utils import (
    FIGURES_DIR,
    METRICS_DIR,
    MODEL_PATH,
    apply_thesis_style,
    ensure_output_dirs,
    load_test_csv,
    save_json,
)
from src.ml.ml_utils import CLASS_NAMES, load_model_bundle, prepare_xy
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def _plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list,
    normalize: bool,
    title: str,
    path: Path,
) -> None:
    apply_thesis_style()
    fig, ax = plt.subplots(figsize=(7, 6))

    if normalize:
        cm_plot = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-10)
        fmt = ".2f"
        vmin, vmax = 0.0, 1.0
        cmap = "Blues"
    else:
        cm_plot = cm
        fmt = "d"
        vmin, vmax = 0, int(cm.max())
        cmap = "Blues"

    im = ax.imshow(cm_plot, interpolation="nearest", cmap=cmap, vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.tick_params(labelsize=9)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
    )
    ax.set_xlabel("Predicted class", fontsize=11)
    ax.set_ylabel("True class", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=9)
    plt.setp(ax.get_yticklabels(), fontsize=9)

    thresh = (cm_plot.max() + cm_plot.min()) / 2.0
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = cm_plot[i, j]
            text = f"{val:{fmt}}"
            color = "white" if val > thresh else "black"
            ax.text(j, i, text, ha="center", va="center", fontsize=10, color=color)

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def run() -> dict:
    ensure_output_dirs()
    t0 = time.time()

    print("[Exp 03] Loading model bundle…")
    bundle = load_model_bundle(MODEL_PATH)
    model = bundle["model"]
    class_names = bundle["class_names"]

    print("[Exp 03] Loading test data…")
    df_test = load_test_csv()
    X_test, y_test = prepare_xy(df_test)

    # Align features with model
    model_features = bundle["feature_names"]
    missing_cols = [f for f in model_features if f not in X_test.columns]
    if missing_cols:
        for col in missing_cols:
            X_test[col] = float("nan")
    X_test = X_test[model_features]

    print("[Exp 03] Running predictions…")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    # ── Metrics ───────────────────────────────────────────────────────────
    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    p_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
    r_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    report_str = classification_report(
        y_test, y_pred,
        target_names=class_names,
        zero_division=0,
        digits=4,
    )
    print(report_str)

    # Per-class metrics
    p_per = precision_score(y_test, y_pred, average=None, zero_division=0)
    r_per = recall_score(y_test, y_pred, average=None, zero_division=0)
    f1_per = f1_score(y_test, y_pred, average=None, zero_division=0)

    per_class = {}
    for i, cls in enumerate(class_names):
        per_class[cls] = {
            "precision": round(float(p_per[i]), 4),
            "recall": round(float(r_per[i]), 4),
            "f1": round(float(f1_per[i]), 4),
            "support": int((y_test == i).sum()),
        }

    # ── Save text report ──────────────────────────────────────────────────
    txt_path = METRICS_DIR / "experiment_03_classification_report.txt"
    header = (
        "Experiment 03 — Classification Report\n"
        "Model: Random Forest (results/models/random_forest.pkl)\n"
        "Test subjects: S3, S6, S8\n"
        f"Test windows: {len(y_test)}\n"
        "=" * 60 + "\n\n"
    )
    txt_path.write_text(header + report_str)

    # ── Save JSON metrics ─────────────────────────────────────────────────
    json_path = METRICS_DIR / "experiment_03_classification_metrics.json"
    save_json({
        "experiment": "03_model_classification_report",
        "model_path": str(MODEL_PATH),
        "test_subjects": ["S3", "S6", "S8"],
        "n_test_windows": int(len(y_test)),
        "n_features": int(len(model_features)),
        "overall": {
            "accuracy": round(acc, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "precision_macro": round(p_macro, 4),
            "recall_macro": round(r_macro, 4),
            "f1_macro": round(f1_macro, 4),
            "f1_weighted": round(f1_weighted, 4),
        },
        "per_class": per_class,
        "runtime_seconds": round(time.time() - t0, 2),
    }, json_path)

    # ── Confusion matrices ────────────────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred)

    cm_path = FIGURES_DIR / "experiment_03_confusion_matrix.png"
    _plot_confusion_matrix(
        cm, class_names, normalize=False,
        title="Confusion Matrix — Test Set (S3, S6, S8)",
        path=cm_path,
    )

    cm_norm_path = FIGURES_DIR / "experiment_03_normalized_confusion_matrix.png"
    _plot_confusion_matrix(
        cm, class_names, normalize=True,
        title="Normalized Confusion Matrix — Test Set (S3, S6, S8)",
        path=cm_norm_path,
    )

    runtime = round(time.time() - t0, 2)
    print(f"[Exp 03] Done in {runtime}s.")
    print(f"  Accuracy      : {acc:.4f}")
    print(f"  Balanced Acc  : {bal_acc:.4f}")
    print(f"  Macro F1      : {f1_macro:.4f}")
    print(f"  Weighted F1   : {f1_weighted:.4f}")

    return {
        "status": "success",
        "outputs": [str(txt_path), str(json_path), str(cm_path), str(cm_norm_path)],
        "runtime_seconds": runtime,
        "metrics": {
            "accuracy": round(acc, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "f1_macro": round(f1_macro, 4),
            "f1_weighted": round(f1_weighted, 4),
        },
    }


if __name__ == "__main__":
    run()
