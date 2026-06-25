# Experiments Implementation Report
## AI-Driven Adaptive Signal Processing for Wearable PPG Biosensors

**Date:** 2026-06-25
**Scope:** Thesis experimental layer — Experiments 01–07

---

## 1. Files Created

| File | Purpose |
|------|---------|
| `experiments/experiment_utils.py` | Shared utilities (model loading, signal metrics, plot helpers) |
| `experiments/experiment_01_ai_filter_selection.py` | AI filter selection demo on subject S3 |
| `experiments/experiment_02_filter_comparison.py` | Fixed filters vs AI adaptive filter on S3, S6, S8 |
| `experiments/experiment_03_model_classification_report.py` | Confusion matrix and classification metrics |
| `experiments/experiment_04_roc_pr_curves.py` | Multi-class ROC and Precision-Recall curves |
| `experiments/experiment_05_feature_explainability.py` | Feature importance and optional SHAP analysis |
| `experiments/experiment_06_decision_timeline.py` | Decision behavior timeline for subject S3 |
| `experiments/experiment_07_digital_twin_snapshot.py` | Dashboard snapshot for one selected window |
| `experiments/run_all_experiments.py` | Runner script (01–07) with summary JSON |

---

## 2. Experiment Purposes and Outputs

### Experiment 01 — AI Filter Selection Demo

**Purpose:** Demonstrate end-to-end AI filter selection on real PPG-DaLiA windows from subject S3.

**Method:** Scans S3 windows with the `PPGInferencePipeline` until one representative window per quality class (Good, Moderate Noise, High Noise, Unusable) is found. Applies the AI-selected filter and generates a 4-panel figure.

**Outputs:**
```
results/metrics/experiment_01_ai_filter_selection.csv
results/metrics/experiment_01_ai_filter_selection.json
results/figures/experiment_01_ai_filter_selection.png
```

---

### Experiment 02 — Fixed Filters vs AI Adaptive Filter

**Purpose:** Compare six filtering strategies on all test windows from subjects S3, S6, S8 (1373 windows × 6 filters = 8238 combinations).

**Strategies compared:**
- `no_filter` — pass-through baseline
- `butterworth_bandpass` — zero-phase Butterworth 0.5–8 Hz
- `moving_average` — uniform convolution kernel=5
- `median_filter` — scipy median kernel=5
- `adaptive_lms` — NLMS with ACC noise reference
- `ai_selected_filter` — filter chosen by the Random Forest decision engine

**Metrics computed per window × filter:**
- `raw_snr`, `filtered_snr`, `snr_delta`
- `raw_peak_count`, `filtered_peak_count`
- `accepted` (True/False)
- `processing_time_ms`

**Note on HR reference:** `mean_hr_reference` is present in test.csv but is NOT used for any decision logic. It is available only for offline post-hoc analysis if needed.

**Outputs:**
```
results/metrics/experiment_02_filter_comparison.csv          (8238 rows)
results/metrics/experiment_02_filter_comparison_summary.csv  (6 rows, one per filter)
results/metrics/experiment_02_filter_comparison.json
results/figures/experiment_02_sqi_improvement.png            (acceptance rate by filter)
results/figures/experiment_02_snr_improvement.png            (SNR distribution by filter)
results/figures/experiment_02_class_snr.png                  (bonus: SNR by class for AI filter)
```

---

### Experiment 03 — Confusion Matrix and Classification Report

**Purpose:** Generate thesis-ready classification evaluation for the test set.

**Method:** Loads `random_forest.pkl` model bundle, prepares features from `test.csv` using the same `prepare_xy()` logic as training (no leakage), runs predictions.

**Metrics:**
- Accuracy: 0.7109
- Balanced Accuracy: 0.5421
- Macro F1: 0.5905
- Weighted F1: 0.6890

**Outputs:**
```
results/metrics/experiment_03_classification_report.txt
results/metrics/experiment_03_classification_metrics.json
results/figures/experiment_03_confusion_matrix.png
results/figures/experiment_03_normalized_confusion_matrix.png
```

---

### Experiment 04 — ROC and Precision-Recall Curves

**Purpose:** Multi-class ROC and PR curves using One-vs-Rest decomposition.

**Method:** RF probability outputs used directly. Classes with fewer than 5 positive samples are skipped with a clear error message (none were skipped in practice).

**AUC scores:**
- Good: 0.9667
- Moderate Noise: 0.9070
- High Noise: 0.9548
- Unusable: 0.9227

**Outputs:**
```
results/metrics/experiment_04_auc_scores.json
results/figures/experiment_04_roc_curves.png
results/figures/experiment_04_precision_recall_curves.png
```

---

### Experiment 05 — Feature Importance and Explainability

**Purpose:** Thesis-ready feature importance analysis with group breakdown and optional SHAP.

**Method:** Uses mean decrease impurity (MDI) from the trained Random Forest. Groups features by prefix (`ppg_`, `acc_`, or `other`).

**Key finding:** `ppg_dominant_frequency` is the top feature (importance 0.1295).

**SHAP:** Gracefully skipped if not installed (not added to requirements). Install with `pip install shap` to enable.

**Outputs:**
```
results/metrics/experiment_05_feature_importance.csv
results/metrics/experiment_05_top_features.json
results/figures/experiment_05_top20_feature_importance.png
results/figures/experiment_05_feature_importance_by_group.png
results/figures/experiment_05_shap_summary.png  (only if shap installed)
```

---

### Experiment 06 — Decision Timeline for One Subject

**Purpose:** Show AI decision behavior over all 544 windows of subject S3.

**Method:** Runs the full `PPGInferencePipeline` on all S3 windows. Generates three timeline plots: quality class over time (colored bands + probability stack), filter selection, and accept/reject with confidence.

**S3 results:**
- Total windows: 544
- Acceptance rate: 97.2%
- Class distribution: Moderate Noise: 353, Good: 111, High Noise: 65, Unusable: 15

**Outputs:**
```
results/metrics/experiment_06_decision_timeline.csv
results/metrics/experiment_06_decision_timeline.json
results/figures/experiment_06_quality_timeline.png
results/figures/experiment_06_filter_timeline.png
results/figures/experiment_06_accept_reject_timeline.png
```

---

### Experiment 07 — Digital Twin Dashboard Snapshot

**Purpose:** Full system state visualization for one selected window as a thesis-ready dashboard figure.

**Method:** Selects the first High Noise or Moderate Noise accepted window from S3. Shows raw PPG, filtered PPG, class probabilities, system metrics, and a textual interpretation.

**Selected window:** Window 3 (Moderate Noise, Butterworth bandpass filter, SNR: 10.82 → 12.74 dB)

**Outputs:**
```
results/metrics/experiment_07_digital_twin_snapshot.json
results/figures/experiment_07_digital_twin_snapshot.png
```

---

## 3. How to Run All Experiments

From the project root:

```bash
python experiments/run_all_experiments.py
```

To run individual experiments:

```bash
python experiments/experiment_01_ai_filter_selection.py
python experiments/experiment_02_filter_comparison.py
python experiments/experiment_03_model_classification_report.py
python experiments/experiment_04_roc_pr_curves.py
python experiments/experiment_05_feature_explainability.py
python experiments/experiment_06_decision_timeline.py
python experiments/experiment_07_digital_twin_snapshot.py
```

All scripts are runnable from the project root and use absolute paths internally.

---

## 4. Architecture Decisions

### No Production Code Modified

All experiments are implemented in the `experiments/` directory. No files in `src/` were modified. The existing pipeline (feature extraction, model, decision engine, filter pipeline) is called exactly as documented.

### Shared Utilities

`experiment_utils.py` provides:
- `load_bundle()` — loads `random_forest.pkl` via `ml_utils.load_model_bundle()`
- `load_subject_windows()` — calls `create_windows_for_subject()` with correct data dir
- `compute_signal_quality()` — uses `QualityFeatureExtractor` for SQI/SNR
- `compute_snr_simple()` — band-ratio SNR from periodogram (for filtered signals)
- `save_json()`, `ensure_output_dirs()`, `apply_thesis_style()` — shared helpers

### Feature Leakage Prevention

- `prepare_xy()` from `ml_utils` is used for all CSV-based experiments (03, 04, 05)
- `quality_*` columns are excluded automatically
- `mean_hr_reference` is excluded from all model inputs
- In Experiment 02, HR reference is noted as available for offline validation only

### Raw Signal Access

Experiments 01, 02, 06, 07 require raw PPG/ACC arrays. These are loaded from the PPG-DaLiA pickle files via `create_windows_for_subject()`. The `window_id` field matches the index in the windowing output, allowing precise alignment with CSV rows.

---

## 5. Runtime Summary

| Experiment | Runtime |
|-----------|---------|
| 01 — AI Filter Selection Demo | 7.5s |
| 02 — Filter Comparison (1373 × 6) | 146.8s |
| 03 — Classification Report | 0.7s |
| 04 — ROC/PR Curves | 0.5s |
| 05 — Feature Explainability | 0.6s |
| 06 — Decision Timeline (544 windows) | 55.1s |
| 07 — Digital Twin Snapshot | 4.9s |
| **Total** | **216.3s** |

---

## 6. Known Limitations

1. **Experiment 02 runtime (147s):** Processing 1373 windows × 6 filters requires running the feature extractor from scratch for each window (since raw PPG arrays are needed). Caching extracted features to disk would reduce this to <5s on re-runs.

2. **SHAP not available by default:** SHAP is not in `requirements.txt`. Experiment 05 gracefully skips SHAP analysis and reports its absence in the JSON output.

3. **SQI not recomputed for filtered signals:** The SQI after filtering is not computed (it would require running `QualityFeatureExtractor` on the filtered signal, which requires ACC). Columns `filtered_sqi` and `sqi_delta` are `None` in Experiment 02. The SNR-based metric (`snr_delta`) is used instead.

4. **Decision timeline (Exp 06) uses inference-time labels:** The 97.2% acceptance rate reflects the model's predictions, not the CSV-based ground-truth labels. This is correct behavior — it demonstrates what the deployed system would decide in real time.

5. **Unusable class recall is low (0.18):** This is a known limitation from the model evaluation. With only 82 Unusable windows in the test set (and very few in training), the RF model struggles to identify them. The confusion matrix in Experiment 03 clearly shows this.

---

## 7. Next Recommended Steps

1. **Thesis chapter: Methods** — Document the real-time label generation protocol, the threshold calibration procedure, and the feature leakage fix. The `PROJECT_REFACTOR_REPORT.md` provides the methodological narrative.

2. **Leave-one-subject-out cross-validation** — Run LOSO-CV for an unbiased generalization estimate across all 15 subjects.

3. **Post-hoc validation** — Correlate `quality_class` labels with `quality_hr_error` (stored in CSV) to verify scientific alignment between rule-based labels and actual HR accuracy.

4. **SHAP analysis** — `pip install shap` and re-run Experiment 05 to add SHAP summary plots to the thesis.

5. **Unusable class improvement** — Consider SMOTE oversampling, threshold relaxation, or merging High Noise + Unusable before re-training.

6. **Feature reduction** — The 42 redundant feature pairs identified in feature selection suggest the model can be simplified to ~20-25 non-redundant features without performance loss.
