"""
Dataset Builder for PPG-DaLiA Feature Dataset

This script:
1. Loads windowed PPG/ACC data per subject.
2. Extracts features for each window.
3. Validates target labels.
4. Saves the complete feature dataset.
5. Saves metadata for reproducibility.

Important:
target_class is expected to be created inside FeatureExtractor / quality_features.
This script only maps target_class to target_id.
"""

import json
import sys
from pathlib import Path
from typing import List

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT_DIR))

from src.features.feature_extractor import FeatureExtractor
from src.segmentation.windowing import create_windows_for_subject


CLASS_MAP = {
    "Good": 0,
    "Moderate Noise": 1,
    "High Noise": 2,
    "Unusable": 3,
}

WINDOW_LENGTH_SECONDS = 8.0
OVERLAP = 0.5


def validate_subject_dataframe(df: pd.DataFrame, subject_id: str) -> None:
    if df.empty:
        raise ValueError(f"No feature rows created for subject {subject_id}")

    if "target_class" not in df.columns:
        raise ValueError(
            "Missing target_class column. "
            "Check FeatureExtractor or quality_features.py."
        )

    unknown_labels = set(df["target_class"].dropna().unique()) - set(CLASS_MAP.keys())

    if unknown_labels:
        raise ValueError(
            f"Unknown target_class labels for {subject_id}: {unknown_labels}"
        )

    if df["target_class"].isna().any():
        raise ValueError(f"Missing target_class values for subject {subject_id}")


def build_features_for_subject(
    subject_id: str,
    data_dir: str = "data/ppg_dalia",
) -> pd.DataFrame:
    print(f"Processing {subject_id}...")

    windows = create_windows_for_subject(
        subject_id=subject_id,
        data_dir=data_dir,
        window_length_seconds=WINDOW_LENGTH_SECONDS,
        overlap=OVERLAP,
    )

    if not windows:
        raise ValueError(f"No windows created for subject {subject_id}")

    extractor = FeatureExtractor()
    feature_vectors = extractor.extract_from_windows(windows)
    df = extractor.to_dataframe(feature_vectors)

    validate_subject_dataframe(df, subject_id)

    df["target_id"] = df["target_class"].map(CLASS_MAP).astype(int)

    print(f"{subject_id}: {len(df)} windows")

    return df


def build_dataset(
    subject_ids: List[str],
    data_dir: str = "data/ppg_dalia",
    output_name: str = "ppg_dalia_features.csv",
) -> pd.DataFrame:
    all_dfs = []

    for subject_id in subject_ids:
        subject_df = build_features_for_subject(
            subject_id=subject_id,
            data_dir=data_dir,
        )
        all_dfs.append(subject_df)

    full_df = pd.concat(all_dfs, ignore_index=True)

    output_dir = ROOT_DIR / "results" / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / output_name
    full_df.to_csv(output_path, index=False)

    metadata = {
        "dataset": "PPG-DaLiA",
        "subjects": subject_ids,
        "num_subjects": len(subject_ids),
        "total_windows": int(len(full_df)),
        "window_length_seconds": WINDOW_LENGTH_SECONDS,
        "overlap": OVERLAP,
        "num_columns": int(full_df.shape[1]),
        "class_map": CLASS_MAP,
        "output_file": str(output_path),
        "class_distribution": full_df["target_class"].value_counts().to_dict(),
        "subject_distribution": full_df["subject_id"].value_counts().sort_index().to_dict()
        if "subject_id" in full_df.columns else None,
    }

    metadata_path = output_dir / output_name.replace(".csv", "_metadata.json")

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print("\nDataset created successfully.")
    print(f"Shape: {full_df.shape}")
    print(f"Saved CSV: {output_path}")
    print(f"Saved metadata: {metadata_path}")

    print("\nClass distribution:")
    print(full_df["target_class"].value_counts())

    print("\nClass distribution (%):")
    print((full_df["target_class"].value_counts(normalize=True) * 100).round(2))

    return full_df


if __name__ == "__main__":
    SUBJECT_IDS = [
        "S1", "S2", "S3", "S4", "S5",
        "S6", "S7", "S8", "S9", "S10",
        "S11", "S12", "S13", "S14", "S15",
    ]

    build_dataset(SUBJECT_IDS)