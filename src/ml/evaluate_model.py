"""
Evaluate the trained Random Forest model on the held-out test set.

Loads the model bundle produced by train_model.py and validates that the
feature columns match before running predictions.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from src.ml.ml_utils import (
    load_dataset,
    load_model_bundle,
    prepare_xy,
    validate_feature_alignment,
)


TEST_FILE = ROOT / "results" / "tables" / "test.csv"
MODEL_FILE = ROOT / "results" / "models" / "random_forest.pkl"
METRICS_DIR = ROOT / "results" / "metrics"
FIGURES_DIR = ROOT / "results" / "figures"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("Loading model bundle and test dataset...")

    bundle = load_model_bundle(MODEL_FILE)
    model = bundle["model"]
    trained_features = bundle["feature_names"]
    class_names = bundle["class_names"]

    test_df = load_dataset(TEST_FILE)
    X_test, y_test = prepare_xy(test_df)

    validate_feature_alignment(
        expected_features=trained_features,
        actual_features=X_test.columns.tolist(),
        context="test",
    )

    X_test = X_test[trained_features]

    print(f"Test shape : {X_test.shape}")

    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "precision_macro": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
    }

    with open(METRICS_DIR / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    report = classification_report(
        y_test, y_pred, target_names=class_names, zero_division=0
    )

    with open(METRICS_DIR / "test_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    cm = confusion_matrix(y_test, y_pred)
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    display.plot(values_format="d", xticks_rotation=30)
    plt.title("Random Forest - Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrix_test.png", dpi=300)
    plt.close()

    feature_importance = pd.DataFrame({
        "feature": trained_features,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    feature_importance.to_csv(
        METRICS_DIR / "test_feature_importance_random_forest.csv",
        index=False,
    )

    top20 = feature_importance.head(20)
    plt.figure(figsize=(10, 8))
    plt.barh(top20["feature"][::-1], top20["importance"][::-1])
    plt.title("Top 20 Feature Importance - Random Forest (Test)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance_random_forest.png", dpi=300)
    plt.close()

    print()
    print("Test evaluation completed.")
    print(f"Metrics saved to : {METRICS_DIR}")
    print(f"Figures saved to : {FIGURES_DIR}")
    print()
    print("Test metrics:")
    print(json.dumps(metrics, indent=4))
    print()
    print(report)


if __name__ == "__main__":
    main()
