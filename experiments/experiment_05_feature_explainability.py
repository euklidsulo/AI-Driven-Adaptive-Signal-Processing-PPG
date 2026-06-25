"""
Experiment 05 — Feature Importance and Explainability

Generates thesis-ready feature importance outputs from the trained
Random Forest model. Computes importance by feature group (ppg/acc/other)
and attempts a SHAP summary plot if SHAP is installed.

Outputs:
  results/metrics/experiment_05_feature_importance.csv
  results/metrics/experiment_05_top_features.json
  results/figures/experiment_05_top20_feature_importance.png
  results/figures/experiment_05_feature_importance_by_group.png
  results/figures/experiment_05_shap_summary.png  (if SHAP available)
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
    load_train_csv,
    save_json,
)
from src.ml.ml_utils import CLASS_NAMES, load_model_bundle, prepare_xy

# Feature group definitions by column prefix
FEATURE_GROUPS = {
    "ppg": "ppg_",
    "acc": "acc_",
}


def _assign_group(feature_name: str) -> str:
    for group, prefix in FEATURE_GROUPS.items():
        if feature_name.startswith(prefix):
            return group
    return "other"


def _plot_top20(importances: pd.DataFrame) -> None:
    apply_thesis_style()
    top20 = importances.head(20)

    group_colors = {"ppg": "#3498db", "acc": "#e74c3c", "other": "#2ecc71"}
    colors = [group_colors.get(g, "#aaaaaa") for g in top20["group"]]

    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(
        top20["feature"][::-1],
        top20["importance"][::-1],
        color=colors[::-1],
        alpha=0.85,
        edgecolor="white",
        linewidth=0.5,
    )
    ax.set_xlabel("Feature importance (mean decrease impurity)")
    ax.set_title(
        "Top 20 Feature Importances — Random Forest\n"
        "Test subjects: S3, S6, S8",
        fontsize=12, fontweight="bold",
    )

    # Add legend for groups
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=group_colors["ppg"], label="PPG features"),
        Patch(facecolor=group_colors["acc"], label="ACC features"),
        Patch(facecolor=group_colors["other"], label="Other features"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "experiment_05_top20_feature_importance.png",
                bbox_inches="tight", dpi=150)
    plt.close(fig)


def _plot_by_group(importances: pd.DataFrame) -> None:
    apply_thesis_style()
    group_sums = importances.groupby("group")["importance"].sum().sort_values(ascending=False)
    group_means = importances.groupby("group")["importance"].mean()
    group_counts = importances.groupby("group")["importance"].count()

    group_colors = {"ppg": "#3498db", "acc": "#e74c3c", "other": "#2ecc71"}
    colors = [group_colors.get(g, "#aaaaaa") for g in group_sums.index]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        "Feature Importance by Feature Group — Random Forest",
        fontsize=13, fontweight="bold",
    )

    # Left: total importance per group
    ax = axes[0]
    bars = ax.bar(group_sums.index, group_sums.values, color=colors, alpha=0.85,
                   edgecolor="black", linewidth=0.8)
    for bar, val in zip(bars, group_sums.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Total importance (summed MDI)")
    ax.set_title("Cumulative importance by group")
    ax.set_ylim(0, max(group_sums.values) * 1.15)

    # Right: mean per-feature importance per group with feature count
    ax2 = axes[1]
    bars2 = ax2.bar(group_means.index, group_means.values, color=colors, alpha=0.85,
                     edgecolor="black", linewidth=0.8)
    for bar, val, cnt in zip(bars2, group_means.values, group_counts.values):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0005,
                 f"{val:.4f}\n(n={cnt})", ha="center", va="bottom", fontsize=9)
    ax2.set_ylabel("Mean per-feature importance")
    ax2.set_title("Mean importance per feature (by group)")
    ax2.set_ylim(0, max(group_means.values) * 1.2)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "experiment_05_feature_importance_by_group.png",
                bbox_inches="tight", dpi=150)
    plt.close(fig)


def _try_shap(model, X_sample: pd.DataFrame, class_names: list) -> dict:
    """Attempt SHAP analysis. Returns status dict."""
    try:
        import shap
    except ImportError:
        return {
            "shap_available": False,
            "note": "SHAP not installed. Run 'pip install shap' to enable SHAP analysis.",
        }

    try:
        print("[Exp 05] Computing SHAP values (this may take a minute)…")
        # Use a subsample for speed
        n_sample = min(200, len(X_sample))
        X_shap = X_sample.sample(n=n_sample, random_state=42)

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_shap)

        apply_thesis_style()

        if isinstance(shap_values, list):
            # Multi-class: use mean absolute SHAP across classes
            shap_mean = np.mean([np.abs(sv) for sv in shap_values], axis=0)
            shap_for_plot = shap_values
        else:
            shap_mean = np.abs(shap_values)
            shap_for_plot = shap_values

        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(
            shap_for_plot,
            X_shap,
            class_names=class_names,
            show=False,
            plot_type="bar",
        )
        plt.title("SHAP Feature Importance (mean |SHAP value|)",
                  fontsize=12, fontweight="bold")
        plt.tight_layout()
        fig = plt.gcf()
        shap_path = FIGURES_DIR / "experiment_05_shap_summary.png"
        fig.savefig(shap_path, bbox_inches="tight", dpi=150)
        plt.close("all")

        return {
            "shap_available": True,
            "n_samples_used": n_sample,
            "shap_figure": str(shap_path),
        }

    except Exception as e:
        return {
            "shap_available": True,
            "error": str(e),
            "note": "SHAP is installed but analysis failed.",
        }


def run() -> dict:
    ensure_output_dirs()
    t0 = time.time()

    print("[Exp 05] Loading model bundle…")
    bundle = load_model_bundle(MODEL_PATH)
    model = bundle["model"]
    feature_names = bundle["feature_names"]
    class_names = bundle["class_names"]

    # ── Feature importances from the RF model ────────────────────────────
    importances_raw = model.feature_importances_
    std_devs = np.std(
        [tree.feature_importances_ for tree in model.estimators_], axis=0
    )

    df_imp = pd.DataFrame({
        "feature": feature_names,
        "importance": importances_raw,
        "std": std_devs,
        "rank": range(1, len(feature_names) + 1),
    })
    df_imp["group"] = df_imp["feature"].map(_assign_group)
    df_imp = df_imp.sort_values("importance", ascending=False).reset_index(drop=True)
    df_imp["rank"] = range(1, len(df_imp) + 1)

    # Save CSV
    csv_path = METRICS_DIR / "experiment_05_feature_importance.csv"
    df_imp.to_csv(csv_path, index=False)

    # ── Top features JSON ─────────────────────────────────────────────────
    top10 = df_imp.head(10)
    group_summary = (
        df_imp.groupby("group")["importance"]
        .agg(total="sum", mean="mean", count="count")
        .reset_index()
        .to_dict(orient="records")
    )

    # ── Figures ───────────────────────────────────────────────────────────
    print("[Exp 05] Generating importance figures…")
    _plot_top20(df_imp)
    _plot_by_group(df_imp)

    # ── SHAP ──────────────────────────────────────────────────────────────
    print("[Exp 05] Loading test data for SHAP…")
    df_test = load_test_csv()
    X_test, _ = prepare_xy(df_test)
    missing_cols = [f for f in feature_names if f not in X_test.columns]
    if missing_cols:
        for col in missing_cols:
            X_test[col] = float("nan")
    X_test = X_test[feature_names]

    shap_result = _try_shap(model, X_test, class_names)
    if shap_result.get("shap_available"):
        print(f"[Exp 05] SHAP: {shap_result.get('shap_figure', shap_result.get('error', 'done'))}")
    else:
        print(f"[Exp 05] SHAP: {shap_result['note']}")

    runtime = round(time.time() - t0, 2)

    json_path = METRICS_DIR / "experiment_05_top_features.json"
    save_json({
        "experiment": "05_feature_explainability",
        "model_path": str(MODEL_PATH),
        "n_features": int(len(feature_names)),
        "top_10_features": top10[["rank", "feature", "importance", "group"]].to_dict(orient="records"),
        "group_summary": group_summary,
        "shap": shap_result,
        "runtime_seconds": runtime,
    }, json_path)

    print(f"[Exp 05] Done in {runtime}s.")
    print(f"  Top feature: {df_imp.iloc[0]['feature']} ({df_imp.iloc[0]['importance']:.4f})")

    outputs = [str(csv_path), str(json_path),
               str(FIGURES_DIR / "experiment_05_top20_feature_importance.png"),
               str(FIGURES_DIR / "experiment_05_feature_importance_by_group.png")]
    if shap_result.get("shap_figure"):
        outputs.append(shap_result["shap_figure"])

    return {
        "status": "success",
        "outputs": outputs,
        "runtime_seconds": runtime,
    }


if __name__ == "__main__":
    run()
