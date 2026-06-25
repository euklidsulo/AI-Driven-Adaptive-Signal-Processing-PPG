"""
Experiment 01 — AI Filter Selection Demo

Demonstrates end-to-end AI filter selection on real PPG-DaLiA windows
from subject S3. Finds one representative window per quality class,
applies the AI-selected filter, and saves a multi-panel figure.

Outputs:
  results/metrics/experiment_01_ai_filter_selection.csv
  results/metrics/experiment_01_ai_filter_selection.json
  results/figures/experiment_01_ai_filter_selection.png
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
    METRICS_DIR,
    MODEL_PATH,
    apply_thesis_style,
    build_window_lookup,
    ensure_output_dirs,
    load_subject_windows,
    save_json,
    time_axis,
)
from src.ml.inference import PPGInferencePipeline

SUBJECT = "S3"
TARGET_CLASSES = ["Good", "Moderate Noise", "High Noise", "Unusable"]


def _find_class_windows(pipeline: PPGInferencePipeline, windows: list) -> dict:
    """
    Scan windows in order and return the first window whose predicted class
    matches each target class. Stops early once all 4 classes are found.
    """
    found = {}
    for win in windows:
        if len(found) == len(TARGET_CLASSES):
            break
        result = pipeline.predict(win.ppg, win.acc, apply_filter=True)
        cls = result["predicted_class"]
        if cls not in found:
            found[cls] = {"window": win, "result": result}
    return found


def _build_record(cls: str, win, result: dict) -> dict:
    filter_result = result.get("filter_result", {})
    filtered = filter_result.get("filtered_signal")
    return {
        "subject_id": win.subject_id,
        "window_id": win.window_id,
        "start_time": win.start_time,
        "end_time": win.end_time,
        "predicted_class": cls,
        "selected_filter": result["decision"].get("filter", "n/a"),
        "accepted": result["decision"].get("accept_window", False),
        "confidence": round(max(result["probabilities"].values()), 4),
        "probabilities": result["probabilities"],
        "filter_applied": filter_result.get("filter_name", "n/a"),
        "length_preserved": filter_result.get("metadata", {}).get("length_preserved"),
        "action": result["decision"].get("action", "n/a"),
        "reason": result["decision"].get("reason", ""),
    }


def _make_figure(class_windows: dict) -> plt.Figure:
    apply_thesis_style()

    ordered = [c for c in TARGET_CLASSES if c in class_windows]
    n = len(ordered)
    fig, axes = plt.subplots(n, 1, figsize=(12, 3 * n))
    if n == 1:
        axes = [axes]

    fig.suptitle(
        f"Experiment 01 — AI Filter Selection Demo (Subject {SUBJECT})",
        fontsize=14, fontweight="bold", y=1.01,
    )

    for ax, cls in zip(axes, ordered):
        entry = class_windows[cls]
        win = entry["window"]
        result = entry["result"]
        filter_result = result.get("filter_result", {})

        ppg_raw = win.ppg.astype(np.float64).flatten()
        t = time_axis(len(ppg_raw))
        color = CLASS_COLORS[cls]

        accepted = result["decision"].get("accept_window", False)
        filter_name = result["decision"].get("filter", "n/a")
        confidence = max(result["probabilities"].values())

        if accepted:
            filtered = filter_result.get("filtered_signal")
            ax.plot(t, ppg_raw, color="#bdc3c7", lw=1.0, alpha=0.8, label="Raw PPG")
            if filtered is not None:
                ax.plot(t, filtered, color=color, lw=1.5, label=f"Filtered ({filter_name})")
        else:
            ax.plot(t, ppg_raw, color="#e74c3c", lw=1.2, alpha=0.9, label="Raw PPG (rejected)")
            mid_x = t[len(t) // 2]
            ax.text(
                mid_x, np.nanmean(ppg_raw),
                "REJECTED — UNUSABLE",
                ha="center", va="center", fontsize=13, color="#c0392b",
                fontweight="bold", alpha=0.7,
            )

        prob_str = "  ".join(
            f"{k}: {v:.2f}" for k, v in result["probabilities"].items()
        )
        title = (
            f"Class: {cls}  |  Filter: {filter_name}  "
            f"|  Confidence: {confidence:.2f}\n"
            f"Window {win.window_id}  |  t = {win.start_time:.1f}–{win.end_time:.1f} s"
        )
        ax.set_title(title, fontsize=10, fontweight="bold", color=color)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("PPG amplitude")
        ax.legend(loc="upper right", fontsize=9)

        ax.annotate(
            prob_str,
            xy=(0.01, 0.05), xycoords="axes fraction",
            fontsize=8, color="#555555",
        )

    fig.tight_layout()
    return fig


def run() -> dict:
    ensure_output_dirs()
    t0 = time.time()

    print(f"[Exp 01] Loading raw windows for subject {SUBJECT}…")
    windows = load_subject_windows(SUBJECT)
    print(f"[Exp 01] {len(windows)} windows loaded.")

    print("[Exp 01] Loading inference pipeline…")
    pipeline = PPGInferencePipeline(model_path=MODEL_PATH)

    print("[Exp 01] Scanning windows for one per class…")
    class_windows = _find_class_windows(pipeline, windows)

    missing = [c for c in TARGET_CLASSES if c not in class_windows]
    if missing:
        print(f"[Exp 01] WARNING: Could not find windows for classes: {missing}")

    found_classes = list(class_windows.keys())
    print(f"[Exp 01] Found classes: {found_classes}")

    records = []
    for cls, entry in class_windows.items():
        records.append(_build_record(cls, entry["window"], entry["result"]))

    df = pd.DataFrame(records)
    csv_path = METRICS_DIR / "experiment_01_ai_filter_selection.csv"
    df.to_csv(csv_path, index=False)

    json_path = METRICS_DIR / "experiment_01_ai_filter_selection.json"
    save_json({
        "experiment": "01_ai_filter_selection",
        "subject": SUBJECT,
        "classes_found": found_classes,
        "classes_missing": missing,
        "windows": records,
        "runtime_seconds": round(time.time() - t0, 2),
    }, json_path)

    print("[Exp 01] Generating figure…")
    fig = _make_figure(class_windows)
    fig_path = FIGURES_DIR / "experiment_01_ai_filter_selection.png"
    fig.savefig(fig_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    runtime = round(time.time() - t0, 2)
    print(f"[Exp 01] Done in {runtime}s.")
    print(f"  CSV  : {csv_path}")
    print(f"  JSON : {json_path}")
    print(f"  PNG  : {fig_path}")

    return {
        "status": "success",
        "outputs": [str(csv_path), str(json_path), str(fig_path)],
        "runtime_seconds": runtime,
    }


if __name__ == "__main__":
    run()
