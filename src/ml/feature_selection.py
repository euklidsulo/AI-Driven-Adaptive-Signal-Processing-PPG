"""
Feature selection for PPG signal quality classification.

Produces:
  - Feature ranking by importance
  - Best feature subset (by validation macro F1)
  - Feature correlation matrix and redundancy report
  - Validation curve across subset sizes
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from src.ml.ml_utils import (
    create_random_forest,
    load_dataset,
    prepare_xy,
    save_model_bundle,
    validate_feature_alignment,
    CLASS_NAMES,
    RF_PARAMS,
)


TRAIN_FILE = ROOT / "results" / "tables" / "train.csv"
VALIDATION_FILE = ROOT / "results" / "tables" / "validation.csv"
METRICS_DIR = ROOT / "results" / "metrics"
FIGURES_DIR = ROOT / "results" / "figures"
MODELS_DIR = ROOT / "results" / "models"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Pearson |r| threshold for flagging redundant feature pairs
REDUNDANCY_THRESHOLD = 0.90

# Subset sizes to evaluate; all-features is always appended automatically
FEATURE_SUBSET_SIZES = [10, 15, 20, 25, 30, 40, 50]


def compute_feature_correlation(X: pd.DataFrame) -> pd.DataFrame:
    """Return the full Pearson correlation matrix for the feature matrix."""
    return X.corr(method="pearson")


def find_redundant_pairs(
    corr_matrix: pd.DataFrame, threshold: float = REDUNDANCY_THRESHOLD
) -> pd.DataFrame:
    """
    Return pairs of features whose |Pearson r| exceeds the threshold.

    For each redundant pair, the feature that appears later in the column
    order is marked as the candidate for removal.
    """
    cols = corr_matrix.columns.tolist()
    rows = []

    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr_matrix.iloc[i, j]
            if abs(r) >= threshold:
                rows.append({
                    "feature_a": cols[i],
                    "feature_b": cols[j],
                    "pearson_r": round(float(r), 4),
                    "abs_r": round(abs(float(r)), 4),
                    "candidate_to_drop": cols[j],
                })

    return pd.DataFrame(rows).sort_values("abs_r", ascending=False)


def main():
    print("Loading train and validation data...")

    train_df = load_dataset(TRAIN_FILE)
    validation_df = load_dataset(VALIDATION_FILE)

    X_train, y_train = prepare_xy(train_df)
    X_val, y_val = prepare_xy(validation_df)

    validate_feature_alignment(
        X_train.columns.tolist(),
        X_val.columns.tolist(),
        context="validation",
    )

    n_total = X_train.shape[1]
    print(f"Total available features: {n_total}")

    # ----------------------------------------------------------
    # Feature ranking via full-model importance
    # ----------------------------------------------------------

    print("\nTraining full model for feature ranking...")
    ranking_model = create_random_forest()
    ranking_model.fit(X_train, y_train)

    feature_ranking = pd.DataFrame({
        "feature": X_train.columns,
        "importance": ranking_model.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    feature_ranking.to_csv(METRICS_DIR / "feature_ranking.csv", index=False)

    top20 = feature_ranking.head(20)
    plt.figure(figsize=(10, 8))
    plt.barh(top20["feature"][::-1], top20["importance"][::-1])
    plt.title("Top 20 Feature Importance - Random Forest")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance_top20.png", dpi=300)
    plt.close()

    # ----------------------------------------------------------
    # Feature correlation and redundancy analysis
    # ----------------------------------------------------------

    print("Computing feature correlation matrix...")
    corr_matrix = compute_feature_correlation(X_train)
    corr_matrix.to_csv(METRICS_DIR / "feature_correlation_matrix.csv")

    redundant_pairs = find_redundant_pairs(corr_matrix, threshold=REDUNDANCY_THRESHOLD)
    redundant_pairs.to_csv(METRICS_DIR / "feature_redundancy_pairs.csv", index=False)

    print(f"Redundant pairs (|r| >= {REDUNDANCY_THRESHOLD}): {len(redundant_pairs)}")
    if not redundant_pairs.empty:
        print(redundant_pairs.head(10).to_string(index=False))

    # Correlation of each feature with target_id
    target_corr = (
        pd.concat([X_train, y_train], axis=1)
        .corr(method="pearson")["target_id"]
        .drop("target_id")
        .abs()
        .sort_values(ascending=False)
    )

    target_corr_df = pd.DataFrame({
        "feature": target_corr.index,
        "abs_corr_with_target": target_corr.values,
    })
    target_corr_df.to_csv(METRICS_DIR / "feature_target_correlation.csv", index=False)

    print("\nTop 10 features by |correlation with target_id|:")
    print(target_corr_df.head(10).to_string(index=False))

    # ----------------------------------------------------------
    # Subset size sweep
    # ----------------------------------------------------------

    sizes = sorted(set([n for n in FEATURE_SUBSET_SIZES if n <= n_total] + [n_total]))

    results = []
    print("\nEvaluating feature subset sizes...")

    for n_features in sizes:
        selected = feature_ranking.head(n_features)["feature"].tolist()
        model = create_random_forest()
        model.fit(X_train[selected], y_train)
        y_pred = model.predict(X_val[selected])

        row = {
            "num_features": int(n_features),
            "accuracy": float(accuracy_score(y_val, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_val, y_pred)),
            "f1_macro": float(f1_score(y_val, y_pred, average="macro", zero_division=0)),
            "f1_weighted": float(f1_score(y_val, y_pred, average="weighted", zero_division=0)),
            "selected_features": selected,
        }
        results.append(row)

        print(
            f"  {n_features:3d} features | "
            f"accuracy={row['accuracy']:.4f} | "
            f"balanced_acc={row['balanced_accuracy']:.4f} | "
            f"macro_f1={row['f1_macro']:.4f}"
        )

    results_df = pd.DataFrame([
        {k: v for k, v in r.items() if k != "selected_features"}
        for r in results
    ])
    results_df.to_csv(METRICS_DIR / "feature_selection_results.csv", index=False)

    with open(METRICS_DIR / "feature_selection_details.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    # ----------------------------------------------------------
    # Best feature subset
    # ----------------------------------------------------------

    best_result = max(results, key=lambda x: x["f1_macro"])
    best_features = best_result["selected_features"]

    selection_summary = {
        "selection_criterion": "best validation macro_f1",
        "num_features": best_result["num_features"],
        "validation_metrics": {
            "accuracy": best_result["accuracy"],
            "balanced_accuracy": best_result["balanced_accuracy"],
            "f1_macro": best_result["f1_macro"],
            "f1_weighted": best_result["f1_weighted"],
        },
        "features": best_features,
        "redundant_pairs_found": len(redundant_pairs),
        "redundancy_threshold": REDUNDANCY_THRESHOLD,
    }

    with open(METRICS_DIR / "selected_features.json", "w", encoding="utf-8") as f:
        json.dump(selection_summary, f, indent=4)

    # ----------------------------------------------------------
    # Save feature-selected model bundle
    # ----------------------------------------------------------

    final_model = create_random_forest()
    final_model.fit(X_train[best_features], y_train)

    from datetime import datetime, timezone
    training_metadata = {
        "source": "feature_selection.py",
        "selection_criterion": "best validation macro_f1",
        "num_features": best_result["num_features"],
        "rf_params": RF_PARAMS,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    save_model_bundle(
        model=final_model,
        feature_names=best_features,
        class_names=CLASS_NAMES,
        training_metadata=training_metadata,
        path=MODELS_DIR / "random_forest_feature_selected.pkl",
    )

    # ----------------------------------------------------------
    # Validation curve figure
    # ----------------------------------------------------------

    plt.figure(figsize=(8, 5))
    plt.plot(results_df["num_features"], results_df["f1_macro"], marker="o", label="Macro F1")
    plt.plot(results_df["num_features"], results_df["balanced_accuracy"], marker="s", linestyle="--", label="Balanced Acc")
    plt.axvline(x=best_result["num_features"], color="red", linestyle=":", alpha=0.7, label=f"Best ({best_result['num_features']} features)")
    plt.title("Feature Selection — Validation Performance")
    plt.xlabel("Number of Features")
    plt.ylabel("Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_selection_macro_f1.png", dpi=300)
    plt.close()

    print()
    print("Feature selection completed.")
    print(f"  Best num features   : {best_result['num_features']}")
    print(f"  Best validation F1  : {best_result['f1_macro']:.4f}")
    print(f"  Redundant pairs     : {len(redundant_pairs)}")
    print()
    print("Saved files:")
    print(f"  {METRICS_DIR / 'feature_ranking.csv'}")
    print(f"  {METRICS_DIR / 'feature_selection_results.csv'}")
    print(f"  {METRICS_DIR / 'feature_redundancy_pairs.csv'}")
    print(f"  {METRICS_DIR / 'feature_target_correlation.csv'}")
    print(f"  {METRICS_DIR / 'feature_correlation_matrix.csv'}")
    print(f"  {METRICS_DIR / 'selected_features.json'}")
    print(f"  {MODELS_DIR / 'random_forest_feature_selected.pkl'}")


if __name__ == "__main__":
    main()
