"""
Experiment 06 — Decision Timeline for One Subject

Shows AI decision behavior over all windows of subject S3 over time.
For every window: predicted_class, selected_filter, accepted, confidence,
start_time, end_time.

Outputs:
  results/metrics/experiment_06_decision_timeline.csv
  results/metrics/experiment_06_decision_timeline.json
  results/figures/experiment_06_quality_timeline.png
  results/figures/experiment_06_filter_timeline.png
  results/figures/experiment_06_accept_reject_timeline.png
"""

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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
    apply_thesis_style,
    build_window_lookup,
    ensure_output_dirs,
    load_subject_windows,
    save_json,
)
from src.ml.inference import PPGInferencePipeline

SUBJECT = "S3"

CLASS_ORDER = ["Good", "Moderate Noise", "High Noise", "Unusable"]
CLASS_IDS   = {cls: i for i, cls in enumerate(CLASS_ORDER)}
CLASS_COLORS_ORDERED = [CLASS_COLORS[c] for c in CLASS_ORDER]

FILTER_ORDER = [
    "no_filter",
    "butterworth_bandpass",
    "adaptive_lms",
    "discard_window",
]
FILTER_IDS = {f: i for i, f in enumerate(FILTER_ORDER)}
FILTER_LABELS = {
    "no_filter": "No filter",
    "butterworth_bandpass": "Butterworth BP",
    "adaptive_lms": "Adaptive LMS",
    "discard_window": "Discard",
}


def _process_windows(pipeline: PPGInferencePipeline, windows: list) -> list:
    """Run inference on all windows. Returns list of record dicts."""
    records = []
    for win in windows:
        result = pipeline.predict(win.ppg, win.acc)
        cls = result["predicted_class"]
        dec = result["decision"]
        probs = result["probabilities"]
        confidence = float(probs.get(cls, 0.0))

        records.append({
            "window_id": int(win.window_id),
            "start_time": float(win.start_time),
            "end_time": float(win.end_time),
            "predicted_class": cls,
            "selected_filter": dec.get("filter", "n/a"),
            "accepted": bool(dec.get("accept_window", False)),
            "action": dec.get("action", "n/a"),
            "confidence": round(confidence, 4),
            "prob_good": round(float(probs.get("Good", 0.0)), 4),
            "prob_moderate": round(float(probs.get("Moderate Noise", 0.0)), 4),
            "prob_high": round(float(probs.get("High Noise", 0.0)), 4),
            "prob_unusable": round(float(probs.get("Unusable", 0.0)), 4),
        })

    return records


def _make_quality_timeline(df: pd.DataFrame, path: Path) -> None:
    apply_thesis_style()
    fig, axes = plt.subplots(2, 1, figsize=(16, 7), sharex=True)
    fig.suptitle(
        f"Experiment 06 — Quality Class Timeline (Subject {SUBJECT})",
        fontsize=13, fontweight="bold",
    )

    # Top: class as colored bands
    ax = axes[0]
    for _, row in df.iterrows():
        cls = row["predicted_class"]
        color = CLASS_COLORS.get(cls, "#cccccc")
        ax.axvspan(row["start_time"], row["end_time"], alpha=0.6,
                   color=color, linewidth=0)

    ax.set_yticks([])
    ax.set_ylabel("Quality class")
    ax.set_title("Predicted quality class over time")

    legend_patches = [
        mpatches.Patch(color=CLASS_COLORS[c], label=c, alpha=0.7)
        for c in CLASS_ORDER
    ]
    ax.legend(handles=legend_patches, loc="upper right", fontsize=9, ncol=2)

    # Bottom: class probability stacked area
    ax2 = axes[1]
    t = df["start_time"].values
    probs = np.column_stack([
        df["prob_good"].values,
        df["prob_moderate"].values,
        df["prob_high"].values,
        df["prob_unusable"].values,
    ])
    colors = [CLASS_COLORS[c] for c in CLASS_ORDER]
    ax2.stackplot(t, probs.T, colors=colors, alpha=0.75, labels=CLASS_ORDER)
    ax2.set_ylabel("Class probability")
    ax2.set_xlabel("Time (s)")
    ax2.set_title("Stacked class probabilities over time")
    ax2.legend(loc="upper right", fontsize=9, ncol=2)
    ax2.set_ylim(0, 1)

    for ax_ in axes:
        ax_.set_xlim(df["start_time"].min(), df["end_time"].max())

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def _make_filter_timeline(df: pd.DataFrame, path: Path) -> None:
    apply_thesis_style()
    fig, ax = plt.subplots(figsize=(16, 4))
    fig.suptitle(
        f"Experiment 06 — Selected Filter Timeline (Subject {SUBJECT})",
        fontsize=13, fontweight="bold",
    )

    filter_to_yval = {f: i for i, f in enumerate(FILTER_ORDER)}
    used_filters = df["selected_filter"].unique()

    for _, row in df.iterrows():
        fname = row["selected_filter"]
        yval = filter_to_yval.get(fname, len(FILTER_ORDER))
        color = FILTER_COLORS.get(
            {"discard_window": "no_filter"}.get(fname, fname), "#aaaaaa"
        )
        if fname == "discard_window":
            color = "#e74c3c"
        ax.barh(
            yval,
            row["end_time"] - row["start_time"],
            left=row["start_time"],
            height=0.8,
            color=color, alpha=0.75, linewidth=0,
        )

    ytick_labels = [FILTER_LABELS.get(f, f) for f in FILTER_ORDER]
    ax.set_yticks(range(len(FILTER_ORDER)))
    ax.set_yticklabels(ytick_labels, fontsize=10)
    ax.set_xlabel("Time (s)")
    ax.set_title("AI-selected filter per window")
    ax.set_xlim(df["start_time"].min(), df["end_time"].max())
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def _make_accept_reject_timeline(df: pd.DataFrame, path: Path) -> None:
    apply_thesis_style()
    fig, axes = plt.subplots(2, 1, figsize=(16, 6), sharex=True)
    fig.suptitle(
        f"Experiment 06 — Accept / Reject Timeline (Subject {SUBJECT})",
        fontsize=13, fontweight="bold",
    )

    accepted = df[df["accepted"] == True]
    rejected = df[df["accepted"] == False]

    # Top: accept/reject bands
    ax = axes[0]
    for _, row in accepted.iterrows():
        ax.axvspan(row["start_time"], row["end_time"], alpha=0.5,
                   color="#2ecc71", linewidth=0)
    for _, row in rejected.iterrows():
        ax.axvspan(row["start_time"], row["end_time"], alpha=0.5,
                   color="#e74c3c", linewidth=0)

    ax.set_yticks([])
    ax.set_ylabel("Decision")
    acc_rate = df["accepted"].mean() * 100
    ax.set_title(f"Accept (green) / Reject (red) — Acceptance rate: {acc_rate:.1f}%")
    legend_patches = [
        mpatches.Patch(color="#2ecc71", label="Accepted", alpha=0.7),
        mpatches.Patch(color="#e74c3c", label="Rejected", alpha=0.7),
    ]
    ax.legend(handles=legend_patches, loc="upper right", fontsize=10)

    # Bottom: confidence over time
    ax2 = axes[1]
    t_mid = (df["start_time"].values + df["end_time"].values) / 2
    conf = df["confidence"].values
    colors = ["#2ecc71" if a else "#e74c3c" for a in df["accepted"]]
    ax2.scatter(t_mid, conf, c=colors, s=8, alpha=0.7, linewidth=0)
    ax2.axhline(0.5, color="#999999", lw=1.0, ls="--", alpha=0.7)
    ax2.set_ylabel("Confidence (predicted class prob.)")
    ax2.set_xlabel("Time (s)")
    ax2.set_title("Per-window confidence score")
    ax2.set_ylim(0, 1)

    for ax_ in axes:
        ax_.set_xlim(df["start_time"].min(), df["end_time"].max())

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def run() -> dict:
    ensure_output_dirs()
    t0 = time.time()

    print(f"[Exp 06] Loading raw windows for subject {SUBJECT}…")
    windows = load_subject_windows(SUBJECT)
    print(f"[Exp 06] {len(windows)} windows loaded.")

    print("[Exp 06] Loading inference pipeline…")
    pipeline = PPGInferencePipeline(model_path=MODEL_PATH)

    print("[Exp 06] Running inference on all windows…")
    records = _process_windows(pipeline, windows)
    print(f"[Exp 06] Processed {len(records)} windows.")

    df = pd.DataFrame(records)

    csv_path = METRICS_DIR / "experiment_06_decision_timeline.csv"
    df.to_csv(csv_path, index=False)

    # Summary stats
    class_dist = df["predicted_class"].value_counts().to_dict()
    filter_dist = df["selected_filter"].value_counts().to_dict()
    acc_rate = float(df["accepted"].mean())

    json_path = METRICS_DIR / "experiment_06_decision_timeline.json"
    save_json({
        "experiment": "06_decision_timeline",
        "subject": SUBJECT,
        "n_windows": int(len(df)),
        "time_range_seconds": [float(df["start_time"].min()), float(df["end_time"].max())],
        "acceptance_rate": round(acc_rate, 4),
        "class_distribution": class_dist,
        "filter_distribution": filter_dist,
        "mean_confidence": round(float(df["confidence"].mean()), 4),
        "runtime_seconds": round(time.time() - t0, 2),
    }, json_path)

    # ── Figures ───────────────────────────────────────────────────────────
    print("[Exp 06] Generating timeline figures…")
    qt_path = FIGURES_DIR / "experiment_06_quality_timeline.png"
    ft_path = FIGURES_DIR / "experiment_06_filter_timeline.png"
    ar_path = FIGURES_DIR / "experiment_06_accept_reject_timeline.png"

    _make_quality_timeline(df, qt_path)
    _make_filter_timeline(df, ft_path)
    _make_accept_reject_timeline(df, ar_path)

    runtime = round(time.time() - t0, 2)
    print(f"[Exp 06] Done in {runtime}s.")
    print(f"  Windows: {len(df)} | Acceptance rate: {acc_rate*100:.1f}%")
    print(f"  Class distribution: {class_dist}")

    return {
        "status": "success",
        "outputs": [str(csv_path), str(json_path), str(qt_path), str(ft_path), str(ar_path)],
        "runtime_seconds": runtime,
    }


if __name__ == "__main__":
    run()
