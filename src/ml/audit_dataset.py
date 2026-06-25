"""
Dataset Audit for PPG-DaLiA Feature Dataset
Version 2: leakage, correlation and feature importance audit.
"""

from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "results" / "tables" / "ppg_dalia_features.csv"
FEATURE_IMPORTANCE_FILE = ROOT / "results" / "metrics" / "feature_importance_random_forest.csv"


TARGET_COLUMNS = [
    "target_id",
    "target_class",
]

METADATA_COLUMNS = [
    "subject_id",
    "activity_id",
    "activity_name",
    "window_start",
    "window_end",
]

LEAKAGE_KEYWORDS = [
    "target",
    "label",
    "class",
    "quality",
    "sqi",
    "score",
    "noise",
    "decision",
    "usable",
]


def print_title(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def get_feature_columns(df):
    excluded = set(TARGET_COLUMNS + METADATA_COLUMNS)
    feature_cols = [col for col in df.columns if col not in excluded]
    numeric_feature_cols = df[feature_cols].select_dtypes(include="number").columns.tolist()
    return numeric_feature_cols


def basic_audit(df):
    print_title("Basic dataset information")
    print(f"Rows    : {len(df)}")
    print(f"Columns : {len(df.columns)}")

    print_title("Column names")
    for i, col in enumerate(df.columns, start=1):
        print(f"{i:02d}. {col}")

    print_title("Missing values")
    missing = df.isna().sum()
    missing = missing[missing > 0]

    if len(missing) == 0:
        print("No missing values.")
    else:
        print(missing)

    print_title("Duplicate rows")
    print(f"Duplicate rows: {df.duplicated().sum()}")

    print_title("Class distribution")
    print(df["target_class"].value_counts())

    print_title("Class distribution (%)")
    print((df["target_class"].value_counts(normalize=True) * 100).round(2))

    print_title("Subject distribution")
    print(df["subject_id"].value_counts().sort_index())


def constant_feature_audit(df, feature_cols):
    print_title("Constant and near-constant features")

    constant = []
    near_constant = []

    for col in feature_cols:
        unique_count = df[col].nunique(dropna=False)

        if unique_count == 1:
            constant.append(col)
            continue

        top_frequency = df[col].value_counts(normalize=True, dropna=False).iloc[0]

        if top_frequency > 0.99:
            near_constant.append((col, round(float(top_frequency), 4)))

    if constant:
        print("\nConstant features:")
        for col in constant:
            print(f"- {col}")
    else:
        print("\nNo constant features.")

    if near_constant:
        print("\nNear-constant features (>99% same value):")
        for col, freq in near_constant:
            print(f"- {col}: {freq}")
    else:
        print("\nNo near-constant features.")


def leakage_name_audit(feature_cols):
    print_title("Potential leakage by feature name")

    suspicious = []

    for col in feature_cols:
        lower_col = col.lower()
        matched_keywords = [kw for kw in LEAKAGE_KEYWORDS if kw in lower_col]

        if matched_keywords:
            suspicious.append((col, matched_keywords))

    if not suspicious:
        print("No suspicious feature names found.")
        return

    print("Suspicious feature names found:")
    for col, keywords in suspicious:
        print(f"- {col}  | matched: {', '.join(keywords)}")

    print("\nInterpretation:")
    print(
        "These columns are not automatically wrong, but they must be checked. "
        "If any of them were used to generate target_class or target_id, "
        "they should not be used as model input."
    )


def correlation_audit(df, feature_cols):
    print_title("Correlation with target_id")

    correlations = []

    for col in feature_cols:
        if df[col].nunique(dropna=False) <= 1:
            continue

        corr = df[col].corr(df["target_id"])

        if pd.notna(corr):
            correlations.append((col, float(corr), abs(float(corr))))

    corr_df = pd.DataFrame(
        correlations,
        columns=["feature", "correlation_with_target", "abs_correlation"],
    ).sort_values("abs_correlation", ascending=False)

    print("\nTop 25 absolute correlations with target_id:")
    print(corr_df.head(25).to_string(index=False))

    high_corr = corr_df[corr_df["abs_correlation"] >= 0.90]

    print("\nFeatures with |correlation| >= 0.90:")

    if len(high_corr) == 0:
        print("None.")
    else:
        print(high_corr.to_string(index=False))

    output_file = ROOT / "results" / "metrics" / "target_correlation_audit.csv"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    corr_df.to_csv(output_file, index=False)

    print(f"\nSaved correlation audit to: {output_file}")


def feature_importance_audit():
    print_title("Random Forest feature importance")

    if not FEATURE_IMPORTANCE_FILE.exists():
        print("Feature importance file not found.")
        print(f"Expected file: {FEATURE_IMPORTANCE_FILE}")
        return

    importance_df = pd.read_csv(FEATURE_IMPORTANCE_FILE)

    print("\nTop 25 feature importances:")
    print(importance_df.head(25).to_string(index=False))

    dominant = importance_df[importance_df["importance"] >= 0.50]

    print("\nFeatures with importance >= 0.50:")

    if len(dominant) == 0:
        print("None.")
    else:
        print(dominant.to_string(index=False))

    top5_sum = importance_df.head(5)["importance"].sum()
    top10_sum = importance_df.head(10)["importance"].sum()

    print(f"\nTop 5 cumulative importance  : {top5_sum:.4f}")
    print(f"Top 10 cumulative importance : {top10_sum:.4f}")

    if top5_sum > 0.90:
        print(
            "\nWarning: More than 90% of importance is concentrated "
            "in the top 5 features. Check for rule-based or leakage features."
        )


def final_recommendation(df, feature_cols):
    print_title("Recommended ML feature set")

    suspicious_features = []

    for col in feature_cols:
        lower_col = col.lower()

        if any(kw in lower_col for kw in LEAKAGE_KEYWORDS):
            suspicious_features.append(col)

    recommended_features = [col for col in feature_cols if col not in suspicious_features]

    print(f"Total numeric features       : {len(feature_cols)}")
    print(f"Suspicious named features    : {len(suspicious_features)}")
    print(f"Recommended initial features : {len(recommended_features)}")

    print("\nSuspicious features to review manually:")
    if suspicious_features:
        for col in suspicious_features:
            print(f"- {col}")
    else:
        print("None.")

    output_file = ROOT / "results" / "metrics" / "recommended_feature_list.csv"

    pd.DataFrame({"feature": recommended_features}).to_csv(output_file, index=False)

    print(f"\nSaved recommended feature list to: {output_file}")


def main():
    print_title("Loading dataset")

    df = pd.read_csv(DATASET)

    required_columns = {"subject_id", "target_class", "target_id"}
    missing_required = required_columns - set(df.columns)

    if missing_required:
        raise ValueError(f"Missing required columns: {missing_required}")

    feature_cols = get_feature_columns(df)

    basic_audit(df)
    constant_feature_audit(df, feature_cols)
    leakage_name_audit(feature_cols)
    correlation_audit(df, feature_cols)
    feature_importance_audit()
    final_recommendation(df, feature_cols)

    print_title("Audit completed")


if __name__ == "__main__":
    main()