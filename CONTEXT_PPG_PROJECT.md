# CLAUDE_CONTEXT.md
## AI-Driven Adaptive Signal Processing for Wearable PPG Biosensors

Purpose: minimum complete context for Claude to continue implementation in VS Code without reading the chat history.

---

## 1. Project Goal

Build a reproducible Python pipeline for wearable PPG signal-quality classification and adaptive filter selection.

The final system should:

1. load PPG-DaLiA data;
2. create fixed windows;
3. extract PPG and ACC features;
4. build a feature dataset;
5. split data by subjects, not by windows;
6. train ML models for signal-quality classification;
7. evaluate models;
8. implement a decision engine that selects the appropriate filtering strategy;
9. generate tables, metrics, and figures for thesis results.

---

## 2. Current Folder Structure

Expected project root:

```text
TEZA/
├── data/
│   └── ppg_dalia/
│       ├── S1/
│       ├── ...
│       └── S15/
├── experiments/
├── results/
│   ├── figures/
│   ├── metrics/
│   ├── models/
│   ├── splits/
│   └── tables/
├── src/
│   ├── dataset/
│   │   └── loader.py
│   ├── evaluation/
│   ├── features/
│   │   ├── acc_features.py
│   │   ├── dataset_builder.py
│   │   ├── feature_extractor.py
│   │   ├── feature_vector.py
│   │   ├── ppg_features.py
│   │   └── quality_features.py
│   ├── filters/
│   ├── hr_estimation/
│   ├── ml/
│   │   ├── audit_dataset.py
│   │   ├── decision_engine.py
│   │   ├── evaluate_model.py
│   │   ├── feature_selection.py
│   │   ├── inference.py
│   │   ├── split_dataset.py
│   │   └── train_model.py
│   ├── preprocessing/
│   ├── segmentation/
│   │   ├── window.py
│   │   └── windowing.py
│   └── visualization/
│       └── plot_signals.py
├── main.py
├── README.md
└── requirements.txt
```

Do not reorganize the project unless necessary.

---

## 3. Implemented Pipeline

Current execution order:

```bash
python src/features/dataset_builder.py
python src/ml/split_dataset.py
python src/ml/audit_dataset.py
python src/ml/train_model.py
python src/ml/evaluate_model.py
python src/ml/feature_selection.py
```

Current generated files:

```text
results/tables/ppg_dalia_features.csv
results/tables/ppg_dalia_features_metadata.json
results/tables/train.csv
results/tables/validation.csv
results/tables/test.csv
results/splits/split_summary.json
results/models/random_forest.pkl
results/models/random_forest_feature_selected.pkl
results/metrics/validation_metrics.json
results/metrics/validation_classification_report.txt
results/metrics/test_metrics.json
results/metrics/test_classification_report.txt
results/metrics/feature_ranking.csv
results/metrics/feature_selection_results.csv
results/metrics/selected_features.json
results/figures/confusion_matrix_test.png
results/figures/feature_importance_random_forest.png
results/figures/feature_importance_top20.png
results/figures/feature_selection_macro_f1.png
```

---

## 4. Dataset

Dataset: PPG-DaLiA.

Subjects used:

```python
SUBJECT_IDS = [
    "S1", "S2", "S3", "S4", "S5",
    "S6", "S7", "S8", "S9", "S10",
    "S11", "S12", "S13", "S14", "S15",
]
```

Current dataset after feature extraction:

```text
8065 windows
78 columns
8-second windows
50% overlap
```

Class map:

```python
CLASS_MAP = {
    "Good": 0,
    "Moderate Noise": 1,
    "High Noise": 2,
    "Unusable": 3,
}
```

Current class distribution:

```text
Unusable        3898
High Noise      2031
Moderate Noise  1408
Good             728
```

---

## 5. Critical Rule: Subject-wise Split Only

Never split randomly by windows.

Use subject-wise split to avoid data leakage.

Current split:

```python
TRAIN_SUBJECTS = [
    "S1", "S2", "S4", "S9", "S10",
    "S11", "S12", "S13", "S14", "S15",
]

VALIDATION_SUBJECTS = ["S5", "S7"]

TEST_SUBJECTS = ["S3", "S6", "S8"]
```

Current split sizes:

```text
Train:      5530 windows
Validation: 1162 windows
Test:       1373 windows
```

---

## 6. Feature Leakage Rules

These columns must NOT be used as ML input:

```python
"subject_id",
"window_id",
"start_time",
"end_time",
"duration",
"dominant_activity",
"mean_hr_reference",
"target_class",
"target_id",
```

Also remove all columns starting with:

```python
"quality_"
```

Reason:

- `mean_hr_reference` is ground-truth HR from dataset and is not available during real-time inference.
- `quality_*` features are diagnostic/label-generation features and caused inflated model performance.
- Initial model reached ~99% due to leakage. This is invalid.
- After leakage removal, performance became realistic.

Every ML script must use the same `prepare_xy()` logic.

Recommended `DROP_COLUMNS`:

```python
DROP_COLUMNS = [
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
```

Recommended leakage removal:

```python
leakage_columns = [col for col in X.columns if col.startswith("quality_")]
X = X.drop(columns=leakage_columns, errors="ignore")
X = X.select_dtypes(include=["number"])
```

---

## 7. Current Model Performance

After removing `quality_*` but before removing `mean_hr_reference`, test performance was around:

```text
Accuracy          ~0.705
Balanced Accuracy ~0.542
Macro F1          ~0.546
Weighted F1       ~0.684
```

After removing both `quality_*` and `mean_hr_reference`, test performance became:

```text
Accuracy          ~0.504
Balanced Accuracy ~0.332
Macro F1          ~0.323
Weighted F1       ~0.458
```

This lower result is more methodologically correct, but indicates that label generation is currently too dependent on `hr_reference`.

---

## 8. Current Methodological Issue

Current `quality_features.py` creates labels using:

```text
SQI + motion_index + peak_consistency + hr_error
```

where:

```python
hr_error = abs(estimated_hr - hr_reference)
```

Problem:

`hr_reference` is not available in real-time inference.

Therefore, the current target labels depend on information unavailable to the deployed model.

Required next implementation task:

Refactor `quality_features.py` so that `quality_class` is generated without using `hr_reference`.

Use only real-time available features:

```text
sqi
snr
spectral_quality
peak_consistency
motion_index
jerk_index
signal_amplitude
num_peaks
```

Keep `hr_error` only for offline validation metrics, not for target generation.

---

## 9. Required Next Task: Redesign quality_features.py

Implement a real-time-compatible label generation protocol.

Target design:

```python
def _class_from_realtime_features(
    self,
    sqi: float,
    snr: float,
    spectral_quality: float,
    peak_consistency: float,
    motion_index: float,
    jerk_index: float,
    signal_amplitude: float,
    num_peaks: int,
) -> str:
    ...
```

Do NOT use `hr_reference` or `hr_error` for assigning `quality_class`.

Suggested initial rule set:

```text
Good:
    sqi >= 0.70
    snr >= 0
    spectral_quality >= 0.45
    peak_consistency >= 0.60
    motion_index < 0.50
    jerk_index < 6.0
    num_peaks >= 5

Moderate Noise:
    sqi >= 0.55
    spectral_quality >= 0.30
    peak_consistency >= 0.35
    motion_index < 0.90

High Noise:
    sqi >= 0.40
    spectral_quality >= 0.18

Unusable:
    otherwise
```

These thresholds are initial and should be adjusted based on class balance and validation results.

Expected output key:

```python
features["quality_class"] = quality_class
```

Do not output `features["class"]`.

---

## 10. FeatureVector Contract

`src/features/feature_vector.py` must map:

```python
quality_features["quality_class"]
```

to:

```python
target_class
```

Correct logic:

```python
for key, value in self.quality_features.items():
    if key == "quality_class":
        output["target_class"] = value
    else:
        output[f"quality_{key}"] = value
```

---

## 11. FeatureExtractor Contract

`src/features/feature_extractor.py` should:

1. extract PPG features;
2. extract ACC features;
3. extract quality features;
4. build `FeatureVector`;
5. require `quality_class` to exist.

Expected:

```python
if "quality_class" not in quality_features:
    raise ValueError("Missing quality_class")
```

---

## 12. Dataset Builder Contract

`dataset_builder.py` should:

1. process S1-S15;
2. call `FeatureExtractor`;
3. create `target_id` from `target_class`;
4. save:
   - `results/tables/ppg_dalia_features.csv`
   - `results/tables/ppg_dalia_features_metadata.json`

Do not create labels inside `dataset_builder.py`.

It only maps labels:

```python
df["target_id"] = df["target_class"].map(CLASS_MAP).astype(int)
```

---

## 13. ML Scripts Contract

All ML scripts must share the same feature preparation logic.

Affected files:

```text
src/ml/train_model.py
src/ml/evaluate_model.py
src/ml/feature_selection.py
src/ml/inference.py
```

The selected training columns must match between train and evaluate.

When saving a model, also save feature column names:

```python
joblib.dump(
    {
        "model": model,
        "features": list(X_train.columns),
        "class_names": CLASS_NAMES,
    },
    MODEL_FILE,
)
```

Recommended improvement:
Refactor repeated `prepare_xy()` into:

```text
src/ml/ml_utils.py
```

Functions:

```python
load_dataset(path)
prepare_xy(df)
create_random_forest()
save_model_bundle(model, feature_names, path)
load_model_bundle(path)
```

---

## 14. Decision Engine Requirement

Create or complete:

```text
src/ml/decision_engine.py
```

Inputs:

```python
predicted_class: str
prediction_probabilities: dict
optional_confidence: float
```

Output:

```python
{
    "quality_class": "...",
    "action": "...",
    "filter": "...",
    "accept_window": True/False,
    "reason": "..."
}
```

Decision mapping:

```text
Good            -> accept, no_filter
Moderate Noise  -> accept, butterworth_bandpass
High Noise      -> accept_with_warning, adaptive_filter
Unusable        -> reject, discard_window
```

---

## 15. Adaptive Filter Requirement

Create filter functions inside:

```text
src/filters/
```

Recommended files:

```text
butterworth.py
median.py
moving_average.py
adaptive_lms.py
filter_pipeline.py
```

`filter_pipeline.py` should expose:

```python
apply_filter_by_decision(ppg, decision, fs=64)
```

---

## 16. Inference Requirement

`src/ml/inference.py` should:

1. receive one PPG/ACC window;
2. extract features;
3. remove forbidden columns;
4. align features with saved model feature list;
5. predict quality class;
6. call decision engine;
7. return result.

Output example:

```python
{
    "predicted_class": "High Noise",
    "probabilities": {
        "Good": 0.02,
        "Moderate Noise": 0.21,
        "High Noise": 0.61,
        "Unusable": 0.16
    },
    "decision": {
        "filter": "adaptive_filter",
        "accept_window": True
    }
}
```

---

## 17. Current Priority Order

Do the next work in this order:

1. Refactor `quality_features.py` to remove HR reference from label generation.
2. Rebuild dataset.
3. Re-run split.
4. Re-run audit.
5. Re-run train.
6. Re-run evaluate.
7. Re-run feature selection.
8. Refactor common ML utilities.
9. Improve model saving/loading with feature names.
10. Implement decision engine.
11. Implement filter pipeline.
12. Implement inference pipeline.

---

## 18. Do Not Do Yet

Do not implement deep learning yet.

Do not switch to XGBoost/LightGBM before label generation is corrected.

Do not optimize hyperparameters until target labels are methodologically correct.

Do not use `mean_hr_reference` as model input.

Do not use `quality_*` as model input.

---

## 19. Validation After quality_features.py Refactor

After refactor, run:

```bash
python src/features/dataset_builder.py
python src/ml/split_dataset.py
python src/ml/audit_dataset.py
python src/ml/train_model.py
python src/ml/evaluate_model.py
python src/ml/feature_selection.py
```

Check:

1. Dataset has 8065 windows.
2. `target_class` exists.
3. `target_id` exists.
4. Class balance is not extremely collapsed.
5. Train/evaluation feature counts match.
6. `mean_hr_reference` does not appear in feature importance.
7. `quality_*` does not appear in feature importance.
8. Results are realistic.

---

## 20. Expected Final Program Architecture

```text
Raw PPG-DaLiA data
    ↓
Dataset loader
    ↓
Windowing
    ↓
Feature extraction
    ↓
Realtime-compatible label generation
    ↓
Subject-wise split
    ↓
ML training
    ↓
Evaluation
    ↓
Decision engine
    ↓
Adaptive filter selection
    ↓
Filtered PPG / rejected window
    ↓
Metrics and figures
```

End.
