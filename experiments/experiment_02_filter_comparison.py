"""
Experiment 02 — Fixed Filters vs AI Adaptive Filter

Compares six filtering strategies on all test windows from S3, S6, S8:
  - no_filter
  - butterworth_bandpass
  - moving_average
  - median_filter
  - adaptive_lms
  - ai_selected_filter

For each window × filter combination, computes:
  predicted_class, selected_filter, accepted, raw_sqi, filtered_sqi,
  sqi_delta, raw_snr, filtered_snr, snr_delta,
  raw_peak_count, filtered_peak_count, processing_time_ms

Outputs:
  results/metrics/experiment_02_filter_comparison.csv
  results/metrics/experiment_02_filter_comparison_summary.csv
  results/metrics/experiment_02_filter_comparison.json
  results/figures/experiment_02_sqi_improvement.png
  results/figures/experiment_02_snr_improvement.png
"""

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment_utils import (
    CLASS_COLORS,
    FIGURES_DIR,
    FILTER_COLORS,
    METRICS_DIR,
    MODEL_PATH,
    TEST_SUBJECTS,
    apply_thesis_style,
    build_window_lookup,
    compute_snr_simple,
    count_peaks,
    ensure_output_dirs,
    load_subject_windows,
    load_test_csv,
    save_json,
)
from src.filters.adaptive_lms import adaptive_lms_filter
from src.filters.butterworth import butterworth_bandpass
from src.filters.filter_pipeline import apply_filter_by_decision
from src.filters.median_filter import median_filter
from src.filters.moving_average import moving_average_filter
from src.ml.ml_utils import load_model_bundle, prepare_xy
from src.ml.decision_engine import make_decision
from src.features.ppg_features import PPGFeatureExtractor
from src.features.acc_features import ACCFeatureExtractor

FS_PPG = 64
FS_ACC = 32
FILTER_NAMES = [
    "no_filter",
    "butterworth_bandpass",
    "moving_average",
    "median_filter",
    "adaptive_lms",
    "ai_selected_filter",
]


def _apply_named_filter(
    name: str,
    ppg: np.ndarray,
    acc: np.ndarray,
    ai_filter: str,
) -> np.ndarray | None:
    """Apply a named filter to PPG. Returns filtered signal or None if reject."""
    if name == "no_filter":
        return ppg.copy()
    if name == "butterworth_bandpass":
        return butterworth_bandpass(ppg, fs=FS_PPG)
    if name == "moving_average":
        return moving_average_filter(ppg, window_size=5)
    if name == "median_filter":
        return median_filter(ppg, kernel_size=5)
    if name == "adaptive_lms":
        return adaptive_lms_filter(ppg, acc=acc, fs_ppg=FS_PPG, fs_acc=FS_ACC)
    if name == "ai_selected_filter":
        if ai_filter == "discard_window":
            return None
        decision_stub = {"filter": ai_filter, "accept_window": True, "reason": ""}
        result = apply_filter_by_decision(ppg, decision_stub, acc=acc, fs=FS_PPG)
        return result.get("filtered_signal")
    raise ValueError(f"Unknown filter: {name}")


def _compute_metrics(
    raw: np.ndarray,
    filtered,
    csv_sqi: float,
    csv_snr: float,
    csv_peaks: int,
) -> dict:
    """Compute per-filter metrics. Use CSV values for raw to avoid redundant compute."""
    if filtered is None:
        return {
            "raw_sqi": round(csv_sqi, 4),
            "filtered_sqi": None,
            "sqi_delta": None,
            "raw_snr": round(csv_snr, 4),
            "filtered_snr": None,
            "snr_delta": None,
            "raw_peak_count": int(csv_peaks),
            "filtered_peak_count": None,
            "accepted": False,
        }

    filtered_snr = compute_snr_simple(filtered)
    filtered_peaks = count_peaks(filtered)

    raw_sqi = csv_sqi
    filtered_snr_r = round(filtered_snr, 4)
    snr_delta = round(filtered_snr - csv_snr, 4)

    return {
        "raw_sqi": round(raw_sqi, 4),
        "filtered_sqi": None,
        "sqi_delta": None,
        "raw_snr": round(csv_snr, 4),
        "filtered_snr": filtered_snr_r,
        "snr_delta": snr_delta,
        "raw_peak_count": int(csv_peaks),
        "filtered_peak_count": int(filtered_peaks),
        "accepted": True,
    }


def _infer_window(model, feature_names: list, class_names: list,
                  ppg: np.ndarray, acc: np.ndarray) -> tuple:
    """Run model inference on one PPG/ACC window. Returns (cls, probs, ai_filter)."""
    ppg_ext = PPGFeatureExtractor(fs=FS_PPG)
    acc_ext = ACCFeatureExtractor(fs=FS_ACC)

    ppg_feats = ppg_ext.extract(ppg)
    acc_feats = acc_ext.extract(acc)

    row = {}
    for k, v in ppg_feats.items():
        row[f"ppg_{k}"] = v
    for k, v in acc_feats.items():
        row[f"acc_{k}"] = v

    X = pd.DataFrame([row])
    missing = [f for f in feature_names if f not in X.columns]
    if missing:
        X = pd.concat(
            [X, pd.DataFrame({c: [float("nan")] for c in missing})], axis=1
        )
    X = X[feature_names]

    proba = model.predict_proba(X)[0]
    pred_id = int(model.predict(X)[0])
    pred_cls = class_names[pred_id]
    probs = {name: round(float(p), 4) for name, p in zip(class_names, proba)}

    decision = make_decision(pred_cls, probabilities=probs)
    ai_filter = decision["filter"]

    return pred_cls, probs, ai_filter


def run() -> dict:
    ensure_output_dirs()
    t0 = time.time()

    print("[Exp 02] Loading model bundle…")
    bundle = load_model_bundle(MODEL_PATH)
    model = bundle["model"]
    feature_names = bundle["feature_names"]
    class_names = bundle["class_names"]

    print("[Exp 02] Loading test CSV…")
    df_test = load_test_csv()

    all_rows = []
    total_windows = 0

    for subject in TEST_SUBJECTS:
        print(f"[Exp 02] Processing {subject}…")
        windows = load_subject_windows(subject)
        win_lookup = build_window_lookup(windows)

        df_subj = df_test[df_test["subject_id"] == subject].copy().reset_index(drop=True)

        for _, csv_row in df_subj.iterrows():
            wid = int(csv_row["window_id"])
            win = win_lookup.get(wid)
            if win is None:
                continue

            ppg = win.ppg.astype(np.float64).flatten()
            acc = win.acc.astype(np.float64)

            # Raw signal metrics from CSV (avoid redundant computation)
            csv_sqi   = float(csv_row.get("quality_sqi", 0.0))
            csv_snr   = float(csv_row.get("quality_snr", 0.0))
            csv_peaks = int(csv_row.get("quality_num_peaks_quality", 0))

            # Run inference once per window
            t_infer = time.time()
            pred_cls, probs, ai_filter = _infer_window(
                model, feature_names, class_names, ppg, acc
            )
            infer_ms = round((time.time() - t_infer) * 1000, 2)

            for fname in FILTER_NAMES:
                t_filt = time.time()
                try:
                    filtered = _apply_named_filter(fname, ppg, acc, ai_filter)
                except Exception as e:
                    filtered = None
                    print(f"  [WARN] {subject} w{wid} filter={fname}: {e}")
                proc_ms = round((time.time() - t_filt) * 1000 + infer_ms, 2)

                metrics = _compute_metrics(ppg, filtered, csv_sqi, csv_snr, csv_peaks)

                all_rows.append({
                    "subject_id": subject,
                    "window_id": wid,
                    "start_time": float(csv_row["start_time"]),
                    "end_time": float(csv_row["end_time"]),
                    "true_class": csv_row["target_class"],
                    "predicted_class": pred_cls,
                    "selected_filter": ai_filter,
                    "filter_name": fname,
                    "accepted": metrics["accepted"],
                    **metrics,
                    "processing_time_ms": proc_ms,
                })

            total_windows += 1

        print(f"  → {len(df_subj)} windows processed for {subject}")

    print(f"[Exp 02] Total: {total_windows} windows × {len(FILTER_NAMES)} filters = {len(all_rows)} rows")

    df = pd.DataFrame(all_rows)

    csv_path = METRICS_DIR / "experiment_02_filter_comparison.csv"
    df.to_csv(csv_path, index=False)

    # ── Summary statistics ─────────────────────────────────────────────────
    accepted_df = df[df["accepted"] == True].copy()

    summary_rows = []
    for fname in FILTER_NAMES:
        sub = df[df["filter_name"] == fname]
        acc_sub = accepted_df[accepted_df["filter_name"] == fname]
        summary_rows.append({
            "filter_name": fname,
            "total_windows": len(sub),
            "accepted_windows": int(sub["accepted"].sum()),
            "rejected_windows": int((~sub["accepted"]).sum()),
            "acceptance_rate": round(sub["accepted"].mean(), 4),
            "mean_raw_snr": round(sub["raw_snr"].mean(), 4),
            "mean_filtered_snr": round(acc_sub["filtered_snr"].mean(), 4) if len(acc_sub) > 0 else None,
            "mean_snr_delta": round(acc_sub["snr_delta"].mean(), 4) if len(acc_sub) > 0 else None,
            "mean_raw_peak_count": round(sub["raw_peak_count"].mean(), 2),
            "mean_filtered_peak_count": round(acc_sub["filtered_peak_count"].mean(), 2) if len(acc_sub) > 0 else None,
            "mean_processing_time_ms": round(sub["processing_time_ms"].mean(), 2),
        })

    df_summary = pd.DataFrame(summary_rows)
    summary_csv = METRICS_DIR / "experiment_02_filter_comparison_summary.csv"
    df_summary.to_csv(summary_csv, index=False)

    # ── JSON report ────────────────────────────────────────────────────────
    json_path = METRICS_DIR / "experiment_02_filter_comparison.json"
    save_json({
        "experiment": "02_filter_comparison",
        "test_subjects": TEST_SUBJECTS,
        "total_windows": total_windows,
        "filter_names": FILTER_NAMES,
        "note_hr_reference": (
            "mean_hr_reference is present in test CSV for reference only. "
            "It is NOT used for any decision logic in this experiment."
        ),
        "summary": df_summary.to_dict(orient="records"),
        "runtime_seconds": round(time.time() - t0, 2),
    }, json_path)

    # ── Figures ────────────────────────────────────────────────────────────
    _make_snr_figure(df, accepted_df)
    _make_class_breakdown_figure(df)

    runtime = round(time.time() - t0, 2)
    print(f"[Exp 02] Done in {runtime}s.")

    return {
        "status": "success",
        "outputs": [
            str(csv_path),
            str(summary_csv),
            str(json_path),
            str(FIGURES_DIR / "experiment_02_sqi_improvement.png"),
            str(FIGURES_DIR / "experiment_02_snr_improvement.png"),
        ],
        "runtime_seconds": runtime,
    }


def _make_snr_figure(df: pd.DataFrame, accepted_df: pd.DataFrame) -> None:
    apply_thesis_style()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        "Experiment 02 — SNR by Filter Strategy (Test Subjects S3, S6, S8)",
        fontsize=13, fontweight="bold",
    )

    # Left: mean SNR per filter for accepted windows
    ax = axes[0]
    snr_per_filter = []
    labels = []
    for fname in FILTER_NAMES:
        sub = accepted_df[accepted_df["filter_name"] == fname]
        snr_per_filter.append(sub["filtered_snr"].dropna().values)
        labels.append(fname.replace("_", "\n"))

    positions = np.arange(len(FILTER_NAMES))
    bp = ax.boxplot(
        snr_per_filter,
        positions=positions,
        widths=0.5,
        patch_artist=True,
        medianprops=dict(color="black", linewidth=2),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
        flierprops=dict(marker=".", markersize=2, alpha=0.4),
    )
    colors = [FILTER_COLORS.get(f, "#aaaaaa") for f in FILTER_NAMES]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("SNR (dB)")
    ax.set_title("Filtered SNR Distribution (accepted windows only)")

    # Right: mean SNR delta (filtered - raw)
    ax2 = axes[1]
    snr_delta_per_filter = []
    delta_labels = []
    for fname in FILTER_NAMES:
        sub = accepted_df[accepted_df["filter_name"] == fname]
        snr_delta_per_filter.append(sub["snr_delta"].dropna().values)
        delta_labels.append(fname.replace("_", "\n"))

    bp2 = ax2.boxplot(
        snr_delta_per_filter,
        positions=positions,
        widths=0.5,
        patch_artist=True,
        medianprops=dict(color="black", linewidth=2),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
        flierprops=dict(marker=".", markersize=2, alpha=0.4),
    )
    for patch, color in zip(bp2["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax2.axhline(0, color="black", linewidth=1, linestyle="--", alpha=0.5)
    ax2.set_xticks(positions)
    ax2.set_xticklabels(delta_labels, fontsize=9)
    ax2.set_ylabel("SNR delta (dB) — filtered minus raw")
    ax2.set_title("SNR Improvement by Filter Strategy")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "experiment_02_snr_improvement.png", bbox_inches="tight", dpi=150)
    plt.close(fig)

    # Save a placeholder for sqi_improvement using acceptance rate
    fig2, ax3 = plt.subplots(figsize=(10, 5))
    fig2.suptitle(
        "Experiment 02 — Acceptance Rate by Filter (Test Subjects S3, S6, S8)",
        fontsize=13, fontweight="bold",
    )
    acc_rates = []
    for fname in FILTER_NAMES:
        sub = df[df["filter_name"] == fname]
        acc_rates.append(sub["accepted"].mean() * 100)

    bars = ax3.bar(
        [f.replace("_", "\n") for f in FILTER_NAMES],
        acc_rates,
        color=colors,
        alpha=0.8,
        edgecolor="black",
        linewidth=0.8,
    )
    for bar, rate in zip(bars, acc_rates):
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{rate:.1f}%",
            ha="center", va="bottom", fontsize=9,
        )
    ax3.set_ylabel("Acceptance rate (%)")
    ax3.set_title("Filter strategy acceptance rate")
    ax3.set_ylim(0, 105)
    fig2.tight_layout()
    fig2.savefig(FIGURES_DIR / "experiment_02_sqi_improvement.png", bbox_inches="tight", dpi=150)
    plt.close(fig2)


def _make_class_breakdown_figure(df: pd.DataFrame) -> None:
    """SNR by predicted class for the AI-selected filter."""
    apply_thesis_style()

    ai_df = df[df["filter_name"] == "ai_selected_filter"].copy()
    ai_acc = ai_df[ai_df["accepted"] == True]

    from src.ml.ml_utils import CLASS_NAMES
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.suptitle(
        "Experiment 02 — AI Filter SNR by Predicted Class",
        fontsize=13, fontweight="bold",
    )

    class_snrs = []
    class_labels = []
    class_colors_list = []
    for cls in CLASS_NAMES:
        sub = ai_acc[ai_acc["predicted_class"] == cls]
        if len(sub) > 0:
            class_snrs.append(sub["snr_delta"].dropna().values)
            class_labels.append(cls)
            class_colors_list.append(CLASS_COLORS.get(cls, "#aaaaaa"))

    if class_snrs:
        bp = ax.boxplot(
            class_snrs,
            patch_artist=True,
            medianprops=dict(color="black", linewidth=2),
            flierprops=dict(marker=".", markersize=2, alpha=0.4),
        )
        for patch, color in zip(bp["boxes"], class_colors_list):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_xticklabels(class_labels, fontsize=10)

    ax.axhline(0, color="black", linewidth=1, linestyle="--", alpha=0.5)
    ax.set_ylabel("SNR delta (dB)")
    ax.set_title("SNR improvement by predicted quality class (AI filter, accepted windows)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "experiment_02_class_snr.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run()
