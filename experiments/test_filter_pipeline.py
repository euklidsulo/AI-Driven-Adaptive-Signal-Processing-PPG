"""
End-to-end test for the adaptive filter pipeline.

Loads one subject (S3 — a test-set subject), runs inference on the first
window of each quality class found, applies the selected filter, prints a
summary, and saves:
  - results/figures/filter_pipeline_example.png  (raw vs filtered comparison)
  - results/metrics/filter_pipeline_report.json  (structured test report)
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.filters.filter_pipeline import apply_filter_by_decision
from src.ml.inference import PPGInferencePipeline
from src.segmentation.windowing import create_windows_for_subject


SUBJECT_ID = "S3"
MODEL_PATH = ROOT / "results" / "models" / "random_forest.pkl"
FIGURES_DIR = ROOT / "results" / "figures"
METRICS_DIR = ROOT / "results" / "metrics"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

FS_PPG = 64


def _print_separator(title: str = "") -> None:
    width = 70
    if title:
        pad = (width - len(title) - 2) // 2
        print("=" * pad + f" {title} " + "=" * (width - pad - len(title) - 2))
    else:
        print("=" * width)


def run_filter_test(pipeline: PPGInferencePipeline, window) -> dict:
    """Run inference + filtering on one SignalWindow. Returns result dict."""
    ppg = window.ppg
    acc = window.acc

    result = pipeline.predict(ppg=ppg, acc=acc, apply_filter=True)

    fr = result["filter_result"]

    return {
        "subject_id": window.subject_id,
        "window_id": window.window_id,
        "predicted_class": result["predicted_class"],
        "probabilities": result["probabilities"],
        "action": result["decision"]["action"],
        "filter_name": fr["filter_name"],
        "accepted": fr["accepted"],
        "reason": fr["reason"],
        "input_length": fr["metadata"]["input_length"],
        "output_length": fr["metadata"]["output_length"],
        "length_preserved": fr["metadata"]["length_preserved"],
        "raw_signal": fr["raw_signal"],
        "filtered_signal": fr["filtered_signal"],
    }


def save_comparison_plot(test_results: list, out_path: Path) -> None:
    """Save a 2×2 grid comparing raw and filtered signal for each quality class."""
    accepted = [r for r in test_results if r["accepted"]]

    n_plots = len(accepted)
    if n_plots == 0:
        print("No accepted windows to plot.")
        return

    cols = 2
    rows = (n_plots + 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 4 * rows))
    axes = np.array(axes).flatten()

    t = np.arange(FS_PPG * 8) / FS_PPG  # 8-second time axis

    for idx, res in enumerate(accepted):
        ax = axes[idx]

        raw = res["raw_signal"]
        filt = res["filtered_signal"]

        # Normalise for visual comparison
        raw_norm = (raw - np.mean(raw)) / (np.std(raw) + 1e-10)
        if filt is not None:
            filt_norm = (filt - np.mean(filt)) / (np.std(filt) + 1e-10)

        ax.plot(t, raw_norm, color="steelblue", alpha=0.6, linewidth=0.8, label="Raw")
        if filt is not None:
            ax.plot(t, filt_norm, color="tomato", linewidth=1.2, label=f"Filtered ({res['filter_name']})")

        ax.set_title(
            f"Class: {res['predicted_class']}  |  Window {res['window_id']}",
            fontsize=10,
        )
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Normalised amplitude")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    # Hide any unused subplot panels
    for idx in range(len(accepted), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(
        f"Adaptive Filter Pipeline — Subject {SUBJECT_ID}\n"
        "Raw (blue) vs Filtered (red) PPG signals (z-score normalised)",
        fontsize=12,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Comparison plot saved: {out_path}")


def main() -> None:
    _print_separator("Loading model and windows")

    pipeline = PPGInferencePipeline(model_path=MODEL_PATH)
    print(f"Model loaded. Features: {len(pipeline.feature_names)}")
    print(f"Classes: {pipeline.class_names}")

    windows = create_windows_for_subject(SUBJECT_ID)
    print(f"Windows loaded from {SUBJECT_ID}: {len(windows)}")

    # Collect the first window of each predicted quality class
    _print_separator("Running inference + filter pipeline")

    seen_classes: set = set()
    test_results = []

    for window in windows:
        res = run_filter_test(pipeline, window)
        cls = res["predicted_class"]

        if cls not in seen_classes:
            seen_classes.add(cls)
            test_results.append(res)
            print(
                f"\nWindow {res['window_id']:4d} | Class: {cls:15s} | "
                f"Filter: {res['filter_name']:22s} | "
                f"Accepted: {str(res['accepted']):5s} | "
                f"Lengths: {res['input_length']} → {res['output_length']}"
            )
            print(f"  Reason : {res['reason'][:80]}")
            print(f"  Probs  : { {k: f'{v:.3f}' for k, v in res['probabilities'].items()} }")

        if len(seen_classes) == len(pipeline.class_names):
            break

    _print_separator("Signal length verification")
    all_lengths_ok = True
    for res in test_results:
        if res["accepted"] and not res["length_preserved"]:
            print(f"  FAIL — Window {res['window_id']} length mismatch!")
            all_lengths_ok = False

    if all_lengths_ok:
        print("  All accepted windows preserve signal length.")

    _print_separator("Saving outputs")

    # Comparison plot
    save_comparison_plot(
        test_results,
        out_path=FIGURES_DIR / "filter_pipeline_example.png",
    )

    # JSON report (strip numpy arrays before serialising)
    report_entries = []
    for res in test_results:
        entry = {k: v for k, v in res.items() if k not in ("raw_signal", "filtered_signal")}
        report_entries.append(entry)

    report = {
        "subject": SUBJECT_ID,
        "model_path": str(MODEL_PATH),
        "num_features": len(pipeline.feature_names),
        "files_changed": [
            "src/filters/butterworth.py",
            "src/filters/moving_average.py",
            "src/filters/median_filter.py",
            "src/filters/adaptive_lms.py",
            "src/filters/filter_pipeline.py",
            "src/filters/__init__.py",
            "src/ml/decision_engine.py",
            "src/ml/inference.py",
        ],
        "filters_implemented": {
            "no_filter": "Pass-through, signal returned unchanged.",
            "butterworth_bandpass": "Zero-phase Butterworth BP (0.5–8 Hz, order 4).",
            "adaptive_lms": "NLMS adaptive filter using ACC magnitude as noise reference.",
            "discard_window": "Window rejected, no filtered signal.",
        },
        "decision_mapping": {
            "Good": "no_filter",
            "Moderate Noise": "butterworth_bandpass",
            "High Noise": "adaptive_lms",
            "Unusable": "discard_window",
        },
        "test_status": {
            "all_lengths_preserved": all_lengths_ok,
            "classes_tested": sorted(seen_classes),
            "windows_tested": len(test_results),
        },
        "known_limitations": [
            "LMS convergence uses a fixed mu=0.005 — not tuned per-subject.",
            "ACC is upsampled from 32 Hz to 64 Hz by linear interpolation.",
            "No post-filter SNR measurement is computed yet.",
            "Butterworth highcut=8 Hz may attenuate high-HR signals (>480 BPM unlikely).",
            "Window-to-window filter state is not preserved (each window is independent).",
        ],
        "per_window_results": report_entries,
    }

    report_path = METRICS_DIR / "filter_pipeline_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, default=str)

    print(f"Report saved      : {report_path}")

    _print_separator("Done")
    print(f"Classes tested    : {sorted(seen_classes)}")
    print(f"Windows processed : {len(test_results)}")
    print(f"Length OK         : {all_lengths_ok}")


if __name__ == "__main__":
    main()
