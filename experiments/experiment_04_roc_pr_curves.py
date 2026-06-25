"""
Experiment 04 — ROC and Precision-Recall Curves

Generates multi-class ROC and Precision-Recall curves using a
One-vs-Rest (OvR) decomposition. Handles classes with insufficient
samples gracefully.

Outputs:
  results/metrics/experiment_04_auc_scores.json
  results/figures/experiment_04_roc_curves.png
  results/figures/experiment_04_precision_recall_curves.png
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
    CLASS_COLORS,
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
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

MIN_POSITIVE_SAMPLES = 5


def run() -> dict:
    ensure_output_dirs()
    t0 = time.time()

    print("[Exp 04] Loading model bundle…")
    bundle = load_model_bundle(MODEL_PATH)
    model = bundle["model"]
    class_names = bundle["class_names"]

    print("[Exp 04] Loading test data…")
    df_test = load_test_csv()
    X_test, y_test = prepare_xy(df_test)

    model_features = bundle["feature_names"]
    missing_cols = [f for f in model_features if f not in X_test.columns]
    if missing_cols:
        for col in missing_cols:
            X_test[col] = float("nan")
    X_test = X_test[model_features]

    print("[Exp 04] Running predictions…")
    y_proba = model.predict_proba(X_test)

    # Binarize for OvR
    n_classes = len(class_names)
    class_ids = list(range(n_classes))
    y_bin = label_binarize(y_test, classes=class_ids)

    auc_scores = {}
    ap_scores = {}
    skipped_classes = []

    # ── ROC figure ─────────────────────────────────────────────────────────
    apply_thesis_style()
    fig_roc, ax_roc = plt.subplots(figsize=(8, 7))
    fig_roc.suptitle(
        "Experiment 04 — ROC Curves (One-vs-Rest)\nTest Set: S3, S6, S8",
        fontsize=13, fontweight="bold",
    )

    # ── PR figure ──────────────────────────────────────────────────────────
    fig_pr, ax_pr = plt.subplots(figsize=(8, 7))
    fig_pr.suptitle(
        "Experiment 04 — Precision-Recall Curves (One-vs-Rest)\nTest Set: S3, S6, S8",
        fontsize=13, fontweight="bold",
    )

    linestyles = ["-", "--", "-.", ":"]

    for i, cls_name in enumerate(class_names):
        n_pos = int(y_bin[:, i].sum())
        n_neg = int(len(y_bin) - n_pos)

        if n_pos < MIN_POSITIVE_SAMPLES:
            print(
                f"  [SKIP] Class '{cls_name}': only {n_pos} positive samples "
                f"(min required: {MIN_POSITIVE_SAMPLES})"
            )
            skipped_classes.append({
                "class": cls_name,
                "reason": f"Only {n_pos} positive samples (< {MIN_POSITIVE_SAMPLES})",
            })
            auc_scores[cls_name] = None
            ap_scores[cls_name] = None
            continue

        color = CLASS_COLORS.get(cls_name, "#555555")
        ls = linestyles[i % len(linestyles)]

        # ROC
        try:
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
            roc_auc = auc(fpr, tpr)
            auc_scores[cls_name] = round(float(roc_auc), 4)
            ax_roc.plot(
                fpr, tpr, color=color, lw=2.0, ls=ls,
                label=f"{cls_name}  (AUC = {roc_auc:.3f}, n={n_pos})",
            )
        except Exception as e:
            print(f"  [WARN] ROC failed for '{cls_name}': {e}")
            auc_scores[cls_name] = None

        # PR
        try:
            prec, rec, _ = precision_recall_curve(y_bin[:, i], y_proba[:, i])
            ap = average_precision_score(y_bin[:, i], y_proba[:, i])
            ap_scores[cls_name] = round(float(ap), 4)
            ax_pr.plot(
                rec, prec, color=color, lw=2.0, ls=ls,
                label=f"{cls_name}  (AP = {ap:.3f}, n={n_pos})",
            )
        except Exception as e:
            print(f"  [WARN] PR failed for '{cls_name}': {e}")
            ap_scores[cls_name] = None

    # Finalize ROC
    ax_roc.plot([0, 1], [0, 1], color="#cccccc", lw=1.0, ls="--", label="Random baseline")
    ax_roc.set_xlim([0.0, 1.0])
    ax_roc.set_ylim([0.0, 1.01])
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curves — One-vs-Rest", fontsize=11)
    ax_roc.legend(loc="lower right", fontsize=10)

    # Finalize PR
    ax_pr.set_xlim([0.0, 1.0])
    ax_pr.set_ylim([0.0, 1.01])
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision-Recall Curves — One-vs-Rest", fontsize=11)
    ax_pr.legend(loc="upper right", fontsize=10)

    roc_path = FIGURES_DIR / "experiment_04_roc_curves.png"
    fig_roc.tight_layout()
    fig_roc.savefig(roc_path, bbox_inches="tight", dpi=150)
    plt.close(fig_roc)

    pr_path = FIGURES_DIR / "experiment_04_precision_recall_curves.png"
    fig_pr.tight_layout()
    fig_pr.savefig(pr_path, bbox_inches="tight", dpi=150)
    plt.close(fig_pr)

    # Try macro-average AUC across all available classes
    available_ids = [i for i, cls in enumerate(class_names) if auc_scores.get(cls) is not None]
    if len(available_ids) >= 2:
        try:
            macro_auc = roc_auc_score(
                y_bin[:, available_ids],
                y_proba[:, available_ids],
                average="macro",
                multi_class="ovr",
            )
            macro_auc_val = round(float(macro_auc), 4)
        except Exception:
            macro_auc_val = None
    else:
        macro_auc_val = None

    runtime = round(time.time() - t0, 2)

    json_path = METRICS_DIR / "experiment_04_auc_scores.json"
    save_json({
        "experiment": "04_roc_pr_curves",
        "test_subjects": ["S3", "S6", "S8"],
        "n_test_windows": int(len(y_test)),
        "approach": "One-vs-Rest",
        "min_samples_threshold": MIN_POSITIVE_SAMPLES,
        "roc_auc_per_class": auc_scores,
        "average_precision_per_class": ap_scores,
        "macro_auc_ovr": macro_auc_val,
        "skipped_classes": skipped_classes,
        "runtime_seconds": runtime,
    }, json_path)

    print(f"[Exp 04] AUC scores: {auc_scores}")
    print(f"[Exp 04] Done in {runtime}s.")

    return {
        "status": "success",
        "outputs": [str(json_path), str(roc_path), str(pr_path)],
        "runtime_seconds": runtime,
        "auc_scores": auc_scores,
    }


if __name__ == "__main__":
    run()
