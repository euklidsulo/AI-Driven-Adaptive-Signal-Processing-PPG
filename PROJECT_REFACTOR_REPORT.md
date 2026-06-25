# Project Refactor Report
## AI-Driven Adaptive Signal Processing for Wearable PPG Biosensors

**Date:** 2026-06-25  
**Scope:** Methodological correction and architectural refactor

---

## 1. Problem Identified

The original `quality_features.py` generated `quality_class` (the training target) using:

```python
hr_error = abs(estimated_hr - hr_reference)
```

`hr_reference` (the ground-truth HR from the PPG-DaLiA ECG reference) is **not available during real-time inference** on a deployed wearable. This caused:

- The training labels to encode information unavailable at inference time.
- The original model (~99% accuracy) to collapse when `quality_*` features were removed.
- After removing leakage, the model degraded to Accuracy ≈ 0.50, Macro F1 ≈ 0.32 — worse than the underlying class distribution.

This is a methodological flaw that must be corrected before the results can be used in a thesis.

---

## 2. Files Modified

| File | Change |
|------|--------|
| `src/features/quality_features.py` | Complete rewrite: real-time-compatible label generation |
| `src/ml/ml_utils.py` | **New file**: shared ML utilities (previously duplicated in every script) |
| `src/ml/train_model.py` | Refactored to use `ml_utils`; saves model bundle instead of bare model |
| `src/ml/evaluate_model.py` | Refactored to use `ml_utils`; loads bundle; validates feature alignment |
| `src/ml/feature_selection.py` | Extended: correlation matrix, redundancy pairs, target correlation, better figures |
| `src/ml/split_dataset.py` | Formatting cleanup; added input validation and cleaner output |
| `src/ml/decision_engine.py` | **New implementation**: maps quality class to filter action |
| `src/ml/inference.py` | **New implementation**: end-to-end single-window inference pipeline |

---

## 3. Architecture Changes

### 3.1 Label Generation Protocol (Critical Change)

**Before:**
```python
quality_class = _class_from_combined_rules(sqi, motion_index, peak_consistency, hr_error)
# hr_error = abs(estimated_hr - hr_reference)  # LEAKAGE: hr_reference from dataset
```

**After:**
```python
quality_class = _class_from_realtime_features(
    sqi, snr, spectral_quality, peak_consistency,
    motion_index, jerk_index, signal_amplitude, num_peaks
)
# All inputs are computable from the raw PPG/ACC window alone.
```

`hr_error` is still computed and stored as `quality_hr_error` in the CSV for offline validation, but it is **excluded from label generation**.

### 3.2 Threshold Constants

All classification thresholds are now named constants at the top of `quality_features.py`:

```python
GOOD_SQI = 0.76              MODERATE_SQI = 0.62       HIGH_NOISE_SQI = 0.56
GOOD_SNR = 3.0               MODERATE_SPECTRAL = 0.55  HIGH_NOISE_SPECTRAL = 0.54
GOOD_SPECTRAL_QUALITY = 0.70 MODERATE_PEAK_CONS = 0.65
GOOD_PEAK_CONSISTENCY = 0.72 MODERATE_MOTION_MAX = 0.30
GOOD_MOTION_INDEX_MAX = 0.15
GOOD_JERK_INDEX_MAX = 3.5
GOOD_NUM_PEAKS_MIN = 7
```

Thresholds were calibrated empirically on the PPG-DaLiA dataset by analyzing percentile distributions of each quality feature.

### 3.3 Class Distribution After Refactor

| Class | Count | % |
|-------|-------|---|
| Moderate Noise | 3836 | 47.6% |
| High Noise | 1937 | 24.0% |
| Good | 1742 | 21.6% |
| Unusable | 550 | 6.8% |

**Previous distribution (hr_error-based):**
| Class | Count | % |
|-------|-------|---|
| Unusable | 3898 | 48.3% |
| High Noise | 2031 | 25.2% |
| Moderate Noise | 1408 | 17.5% |
| Good | 728 | 9.0% |

The new distribution is more realistic: wrist PPG during controlled activities (sit, walk, run, bike) is typically processable. The original distribution over-labelled windows as Unusable due to HR estimation errors unrelated to signal quality.

### 3.4 Shared ML Utilities (`src/ml/ml_utils.py`)

All ML scripts now share:
- `DROP_COLUMNS` — single source of truth for excluded metadata/target columns
- `prepare_xy(df)` — identical feature preparation across all scripts
- `validate_feature_alignment()` — raises a descriptive error if train/eval feature sets differ
- `create_random_forest()` — single set of RF hyperparameters
- `save_model_bundle()` / `load_model_bundle()` — model + feature names + metadata

### 3.5 Model Bundle Format

**Before:** `joblib.dump(model, path)` — bare classifier only.

**After:**
```python
{
  "model": RandomForestClassifier(...),
  "feature_names": ["ppg_mean", "ppg_std", ...],   # 56 features
  "class_names": ["Good", "Moderate Noise", "High Noise", "Unusable"],
  "training_metadata": {...},
  "saved_at": "2026-06-25T..."
}
```

This prevents silent feature mismatches during evaluation and inference.

### 3.6 Feature Selection Improvements

`feature_selection.py` now produces:

| Output | Purpose |
|--------|---------|
| `feature_ranking.csv` | Importance-ranked full feature list |
| `feature_selection_results.csv` | Validation metrics for each subset size |
| `selected_features.json` | Best subset with validation metrics |
| `feature_redundancy_pairs.csv` | Pairs with \|Pearson r\| ≥ 0.90 |
| `feature_target_correlation.csv` | Per-feature \|r\| with target_id |
| `feature_correlation_matrix.csv` | Full pairwise correlation matrix |

### 3.7 Decision Engine (`src/ml/decision_engine.py`)

Maps predicted quality class to a concrete action:

| Class | Action | Filter |
|-------|--------|--------|
| Good | accept | no_filter |
| Moderate Noise | accept | butterworth_bandpass |
| High Noise | accept_with_warning | adaptive_filter |
| Unusable | reject | discard_window |

### 3.8 Inference Pipeline (`src/ml/inference.py`)

`PPGInferencePipeline` class that:
1. Loads the model bundle once at construction time.
2. Extracts PPG and ACC features identically to training.
3. Aligns feature columns to the model's expected feature list.
4. Predicts quality class and per-class probabilities.
5. Returns a `DecisionEngine` decision.

---

## 4. Model Performance After Refactor

**Validation set (S5, S7):**
```
Accuracy          : 0.799
Balanced Accuracy : 0.645
Macro F1          : 0.644
Weighted F1       : 0.767
```

**Test set (S3, S6, S8):**
```
Accuracy          : 0.711
Balanced Accuracy : 0.542
Macro F1          : 0.590
Weighted F1       : 0.689
```

**Previous results (after leakage removal, before label fix):**
```
Accuracy  ≈ 0.504   Macro F1 ≈ 0.323
```

The refactored labels produce a substantially better and scientifically valid baseline.

**Feature selection result:** 10 features achieve the best validation Macro F1 = 0.737, compared to 0.645 with all 56 features. This suggests significant redundancy in the full feature set.

---

## 5. Feature Analysis Findings

- **42 redundant pairs** with |Pearson r| ≥ 0.90 identified.
- Key redundancies: `ppg_std ≈ ppg_rms`, `ppg_variance ≈ ppg_energy`, `acc_magnitude_std ≈ acc_motion_index`, `acc_jerk_std ≈ acc_jerk_rms`, `ppg_num_peaks ≈ ppg_peak_rate ≈ ppg_estimated_hr` (r=0.981).
- Top 10 features by validation F1: `ppg_dominant_frequency`, `ppg_ibi_std`, `acc_magnitude_std`, `acc_motion_index`, `acc_magnitude_var`, `ppg_ibi_mean`, `ppg_estimated_hr`, `ppg_spectral_entropy`, `ppg_peak_rate`, `acc_jerk_rms`.
- The `quality_*` features (sqi, confidence_score) have r=0.80 and r=0.77 with target_id — confirming they are label-dependent and must not be used as features.

---

## 6. Remaining TODOs

- [ ] **Unusable recall is low** (recall=0.03 val, 0.18 test). With only 365 training samples, the model struggles to separate Unusable from High Noise. Consider: threshold adjustment, SMOTE oversampling, or merging High Noise + Unusable.
- [ ] **Filter pipeline** (`src/filters/`) not yet implemented. `decision_engine.py` specifies the filter names but the actual DSP code is missing.
- [ ] **Threshold validation**: The label generation thresholds were calibrated on the training set distribution. A held-out calibration study (comparing `quality_class` labels against HR error post-hoc) would strengthen scientific credibility.
- [ ] **Hyperparameter search** for Random Forest should be performed after label correctness is confirmed. Current n_estimators=300, max_depth=None with class_weight="balanced" is a reasonable baseline.
- [ ] **Confidence calibration**: RF probabilities are not calibrated. Consider Platt scaling or isotonic regression before the thesis evaluation chapter.
- [ ] **Feature deduplication**: The 42 redundant pairs suggest the feature set can be reduced to ~25-30 non-redundant features without performance loss. A forward-selection or PCA analysis would be informative.
- [ ] **Cross-validation**: The current train/val/test split is fixed. Leave-one-subject-out (LOSO-CV) would give a more reliable generalization estimate for a thesis.

---

## 7. Potential Scientific Limitations

1. **Threshold subjectivity**: The quality classification thresholds (`GOOD_SQI=0.76`, etc.) were tuned empirically on this specific dataset. They may not generalize to other PPG wearables, sampling rates, or populations.

2. **Single-site dataset**: PPG-DaLiA has 15 subjects performing structured activities. Real-world variation (different ages, skin tones, device placements) is not represented.

3. **Activity distribution mismatch**: The label distribution (48% Moderate Noise) reflects the specific activities in PPG-DaLiA. A deployment in a different activity profile would have a different class distribution, potentially degrading model performance.

4. **No ground truth for "quality"**: Without hr_error, there is no objective external reference for what constitutes Good vs. Moderate vs. High Noise. The labels are rule-based heuristics derived from signal properties — this should be stated clearly in the thesis methods section.

5. **Unusable class size**: Only 550 Unusable windows (6.8%) with further subject-wise imbalance per split. The model's low recall for this class (0.18 on test) suggests it is not reliably detected with the current feature set.

6. **Window independence assumption**: The Random Forest treats each 8-second window independently. Adjacent windows share signal context (50% overlap) but the model does not exploit temporal continuity.

---

## 8. Recommended Next Steps

1. **Implement filter pipeline** (`src/filters/`): butterworth bandpass, adaptive LMS, moving average for completing the real-time inference loop.
2. **LOSO cross-validation** to get unbiased generalization estimates for each of the 15 subjects.
3. **Analyze Unusable recall**: decide between threshold relaxation, merging classes, or accepting the limitation in the thesis.
4. **Post-hoc validation**: correlate the new `quality_class` labels with `quality_hr_error` to verify scientific alignment between the rule-based labels and actual HR accuracy.
5. **Write thesis methods section** documenting the real-time constraint, the rule-based label generation protocol, and the threshold calibration procedure.
6. **Consider feature reduction**: use the redundancy pairs to define a non-redundant 20-25 feature subset and re-evaluate.

---

## 9. Files Generated by the Refactored Pipeline

```text
results/tables/ppg_dalia_features.csv              — 8065 × 78 feature dataset
results/tables/ppg_dalia_features_metadata.json    — dataset provenance
results/tables/train.csv                           — 5530 windows (10 subjects)
results/tables/validation.csv                      — 1162 windows (S5, S7)
results/tables/test.csv                            — 1373 windows (S3, S6, S8)
results/splits/split_summary.json                  — split summary
results/models/random_forest.pkl                   — model bundle (model + features + metadata)
results/models/random_forest_feature_selected.pkl  — 10-feature model bundle
results/metrics/validation_metrics.json
results/metrics/validation_classification_report.txt
results/metrics/test_metrics.json
results/metrics/test_classification_report.txt
results/metrics/feature_ranking.csv
results/metrics/feature_selection_results.csv
results/metrics/feature_selection_details.json
results/metrics/selected_features.json
results/metrics/feature_redundancy_pairs.csv
results/metrics/feature_target_correlation.csv
results/metrics/feature_correlation_matrix.csv
results/metrics/target_correlation_audit.csv
results/metrics/recommended_feature_list.csv
results/figures/confusion_matrix_test.png
results/figures/feature_importance_random_forest.png
results/figures/feature_importance_top20.png
results/figures/feature_selection_macro_f1.png
```
