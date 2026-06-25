"""
Subject-wise Train / Validation / Test Split

Splits the extracted feature dataset by subjects, not by individual windows.
Subject-wise splitting prevents data leakage because windows from the same
subject share physiological characteristics.
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

INPUT_FILE = ROOT / "results" / "tables" / "ppg_dalia_features.csv"
OUTPUT_TABLES = ROOT / "results" / "tables"
OUTPUT_SPLITS = ROOT / "results" / "splits"

OUTPUT_TABLES.mkdir(parents=True, exist_ok=True)
OUTPUT_SPLITS.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------
# Subject assignment
# These lists must be disjoint and cover all 15 subjects.
# -------------------------------------------------------

TRAIN_SUBJECTS = ["S1", "S2", "S4", "S9", "S10", "S11", "S12", "S13", "S14", "S15"]
VALIDATION_SUBJECTS = ["S5", "S7"]
TEST_SUBJECTS = ["S3", "S6", "S8"]


def _validate_split_config() -> None:
    train = set(TRAIN_SUBJECTS)
    val = set(VALIDATION_SUBJECTS)
    test = set(TEST_SUBJECTS)

    overlap_tv = train & val
    overlap_tt = train & test
    overlap_vt = val & test

    if overlap_tv or overlap_tt or overlap_vt:
        raise ValueError(
            f"Subject split has overlapping sets: "
            f"train∩val={overlap_tv}, train∩test={overlap_tt}, val∩test={overlap_vt}"
        )


def _summarize_split(df: pd.DataFrame) -> dict:
    return {
        "subjects": sorted(df["subject_id"].unique().tolist()),
        "windows": int(len(df)),
        "class_distribution": df["target_class"].value_counts().to_dict(),
        "class_percent": (
            df["target_class"].value_counts(normalize=True) * 100
        ).round(2).to_dict(),
    }


def main():
    _validate_split_config()

    print("Loading dataset...")
    df = pd.read_csv(INPUT_FILE)

    required = {"subject_id", "target_class", "target_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input dataset missing required columns: {sorted(missing)}")

    print(f"Total windows: {len(df)}")

    train_df = df[df["subject_id"].isin(TRAIN_SUBJECTS)].copy()
    validation_df = df[df["subject_id"].isin(VALIDATION_SUBJECTS)].copy()
    test_df = df[df["subject_id"].isin(TEST_SUBJECTS)].copy()

    train_df.to_csv(OUTPUT_TABLES / "train.csv", index=False)
    validation_df.to_csv(OUTPUT_TABLES / "validation.csv", index=False)
    test_df.to_csv(OUTPUT_TABLES / "test.csv", index=False)

    summary = {
        "total_windows": int(len(df)),
        "train": _summarize_split(train_df),
        "validation": _summarize_split(validation_df),
        "test": _summarize_split(test_df),
    }

    with open(OUTPUT_SPLITS / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print()
    print("Subject-wise split completed.")
    print(f"  Train      : {len(train_df):5d} windows  ({', '.join(TRAIN_SUBJECTS)})")
    print(f"  Validation : {len(validation_df):5d} windows  ({', '.join(VALIDATION_SUBJECTS)})")
    print(f"  Test       : {len(test_df):5d} windows  ({', '.join(TEST_SUBJECTS)})")
    print()
    print("Train class distribution:")
    print(train_df["target_class"].value_counts().to_string())
    print()
    print("Validation class distribution:")
    print(validation_df["target_class"].value_counts().to_string())
    print()
    print("Test class distribution:")
    print(test_df["target_class"].value_counts().to_string())


if __name__ == "__main__":
    main()
