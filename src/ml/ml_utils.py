"""
Shared ML utilities for the PPG quality classification pipeline.

All ML scripts (train_model, evaluate_model, feature_selection, inference)
must use the functions from this module to ensure consistent feature
preparation, model serialization, and validation.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


# -------------------------------------------------------
# Dataset constants
# -------------------------------------------------------

CLASS_MAP: Dict[str, int] = {
    "Good": 0,
    "Moderate Noise": 1,
    "High Noise": 2,
    "Unusable": 3,
}

CLASS_NAMES: List[str] = ["Good", "Moderate Noise", "High Noise", "Unusable"]

# Columns that must never appear in the feature matrix.
# Includes metadata, target variables, and leakage sources.
DROP_COLUMNS: List[str] = [
    "subject_id",
    "window_id",
    "start_time",
    "end_time",
    "duration",
    "dominant_activity",
    "mean_hr_reference",
    "target_class",
    "target_id",
]

# -------------------------------------------------------
# Random Forest hyperparameters
# -------------------------------------------------------

RF_PARAMS: Dict = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "class_weight": "balanced",
    "random_state": 42,
    "n_jobs": -1,
}


# -------------------------------------------------------
# Dataset loading
# -------------------------------------------------------

def load_dataset(path: Path) -> pd.DataFrame:
    """Load a CSV dataset and verify the required target columns are present."""
    df = pd.read_csv(path)
    required = {"target_id", "target_class"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Dataset '{path.name}' is missing required columns: {sorted(missing)}"
        )
    return df


# -------------------------------------------------------
# Feature preparation
# -------------------------------------------------------

def prepare_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare the feature matrix X and target vector y from a dataset.

    Drops metadata columns, target columns, and quality_* leakage columns.
    Keeps only numeric features.

    This function must be used identically in train, evaluate, feature_selection,
    and inference to guarantee consistent feature sets.
    """
    if "target_id" not in df.columns:
        raise ValueError("DataFrame is missing 'target_id'. Run split_dataset first.")

    y = df["target_id"].copy()

    X = df.drop(
        columns=[col for col in DROP_COLUMNS if col in df.columns],
        errors="ignore",
    )

    leakage_columns = [col for col in X.columns if col.startswith("quality_")]
    if leakage_columns:
        X = X.drop(columns=leakage_columns)

    X = X.select_dtypes(include=["number"])

    return X, y


# -------------------------------------------------------
# Feature alignment validation
# -------------------------------------------------------

def validate_feature_alignment(
    expected_features: List[str],
    actual_features: List[str],
    context: str = "evaluation",
) -> None:
    """
    Raise a descriptive error if feature columns differ between training and inference.

    Args:
        expected_features: Feature names the model was trained on.
        actual_features:   Feature names in the current dataset.
        context:           Label used in the error message (e.g. "test", "inference").
    """
    expected_set = set(expected_features)
    actual_set = set(actual_features)

    missing = expected_set - actual_set
    extra = actual_set - expected_set

    if missing or extra:
        lines = [f"Feature mismatch detected at {context} stage."]
        if missing:
            lines.append(
                f"  Missing (in training but not in {context}): {sorted(missing)}"
            )
        if extra:
            lines.append(
                f"  Extra (in {context} but not in training): {sorted(extra)}"
            )
        lines.append(
            "Rebuild the dataset and re-run train_model.py to fix this mismatch."
        )
        raise ValueError("\n".join(lines))


# -------------------------------------------------------
# Model factory
# -------------------------------------------------------

def create_random_forest() -> RandomForestClassifier:
    """Return a RandomForestClassifier with the project-standard hyperparameters."""
    return RandomForestClassifier(**RF_PARAMS)


# -------------------------------------------------------
# Model persistence
# -------------------------------------------------------

def save_model_bundle(
    model: RandomForestClassifier,
    feature_names: List[str],
    class_names: List[str],
    training_metadata: Dict,
    path: Path,
) -> None:
    """
    Save a model together with the feature list and metadata it was trained on.

    Storing feature_names prevents silent feature mismatches during evaluation
    and inference.
    """
    bundle = {
        "model": model,
        "feature_names": feature_names,
        "class_names": class_names,
        "training_metadata": training_metadata,
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(bundle, path)


def load_model_bundle(path: Path) -> Dict:
    """
    Load a model bundle saved by save_model_bundle.

    Raises ValueError if the bundle is missing required keys, which indicates
    it was saved by an older version of train_model.py that didn't include
    feature metadata.
    """
    bundle = joblib.load(path)

    if not isinstance(bundle, dict):
        raise ValueError(
            f"Model file at '{path}' is a bare model, not a bundle. "
            "Re-run train_model.py to generate a bundle that includes "
            "feature_names, class_names, and training_metadata."
        )

    required_keys = {"model", "feature_names", "class_names"}
    missing_keys = required_keys - set(bundle.keys())
    if missing_keys:
        raise ValueError(
            f"Model bundle at '{path}' is missing keys: {sorted(missing_keys)}. "
            "Re-run train_model.py to regenerate."
        )

    return bundle
