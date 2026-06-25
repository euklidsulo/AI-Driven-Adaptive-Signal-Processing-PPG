"""
Train Random Forest baseline for PPG signal quality classification.

Saves a model bundle (model + feature_names + class_names + metadata)
instead of a bare model file, so that evaluation and inference can
detect feature mismatches automatically.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from src.ml.ml_utils import (
    CLASS_NAMES,
    RF_PARAMS,
    create_random_forest,
    load_dataset,
    prepare_xy,
    save_model_bundle,
    validate_feature_alignment,
)


TRAIN_FILE = ROOT / "results" / "tables" / "train.csv"
VALIDATION_FILE = ROOT / "results" / "tables" / "validation.csv"
MODEL_DIR = ROOT / "results" / "models"
METRICS_DIR = ROOT / "results" / "metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODEL_DIR / "random_forest.pkl"


def main():
    print("Loading train and validation datasets...")

    train_df = load_dataset(TRAIN_FILE)
    validation_df = load_dataset(VALIDATION_FILE)

    X_train, y_train = prepare_xy(train_df)
    X_val, y_val = prepare_xy(validation_df)

    validate_feature_alignment(
        X_train.columns.tolist(),
        X_val.columns.tolist(),
        context="validation",
    )

    print(f"Train shape      : {X_train.shape}")
    print(f"Validation shape : {X_val.shape}")
    print(f"Features         : {X_train.shape[1]}")

    model = create_random_forest()

    print("\nTraining Random Forest...")
    model.fit(X_train, y_train)

    print("Evaluating on validation set...")
    y_pred = model.predict(X_val)

    metrics = {
        "accuracy": float(accuracy_score(y_val, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_val, y_pred)),
        "precision_macro": float(precision_score(y_val, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_val, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_val, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_val, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_val, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_val, y_pred, average="weighted", zero_division=0)),
    }

    with open(METRICS_DIR / "validation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    report = classification_report(
        y_val, y_pred, target_names=CLASS_NAMES, zero_division=0
    )

    with open(METRICS_DIR / "validation_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    feature_importance = pd.DataFrame({
        "feature": X_train.columns,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    feature_importance.to_csv(
        METRICS_DIR / "feature_importance_random_forest.csv",
        index=False,
    )

    training_metadata = {
        "train_file": str(TRAIN_FILE),
        "validation_file": str(VALIDATION_FILE),
        "train_windows": int(len(X_train)),
        "validation_windows": int(len(X_val)),
        "num_features": int(X_train.shape[1]),
        "rf_params": RF_PARAMS,
        "class_distribution_train": train_df["target_class"].value_counts().to_dict(),
        "class_distribution_val": validation_df["target_class"].value_counts().to_dict(),
        "validation_metrics": metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    save_model_bundle(
        model=model,
        feature_names=X_train.columns.tolist(),
        class_names=CLASS_NAMES,
        training_metadata=training_metadata,
        path=MODEL_FILE,
    )

    print()
    print("Training completed.")
    print(f"Model bundle saved to : {MODEL_FILE}")
    print(f"Metrics saved to      : {METRICS_DIR}")
    print()
    print("Validation metrics:")
    print(json.dumps(metrics, indent=4))
    print()
    print(report)


if __name__ == "__main__":
    main()
