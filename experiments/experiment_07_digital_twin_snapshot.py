"""
Experiment 07 — Digital Twin Dashboard Snapshot

Generates a comprehensive dashboard-style figure for one selected window
from subject S3. Selects a High Noise or Moderate Noise window to
demonstrate the full system state: classification, filtering, metrics,
and system interpretation.

Outputs:
  results/metrics/experiment_07_digital_twin_snapshot.json
  results/figures/experiment_07_digital_twin_snapshot.png
"""

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment_utils import (
    CLASS_COLORS,
    FIGURES_DIR,
    METRICS_DIR,
    MODEL_PATH,
    apply_thesis_style,
    build_window_lookup,
    compute_snr_simple,
    count_peaks,
    ensure_output_dirs,
    load_subject_windows,
    save_json,
    time_axis,
    FS_PPG,
)
from src.ml.inference import PPGInferencePipeline
from src.features.quality_features import QualityFeatureExtractor

SUBJECT = "S3"
PREFERRED_CLASSES = ["High Noise", "Moderate Noise"]


def _find_target_window(pipeline: PPGInferencePipeline, windows: list) -> tuple:
    """Find a High Noise or Moderate Noise window; fall back to any accepted window."""
    first_accepted = None
    for win in windows:
        result = pipeline.predict(win.ppg, win.acc, apply_filter=True)
        cls = result["predicted_class"]
        accepted = result["decision"].get("accept_window", False)
        if cls in PREFERRED_CLASSES and accepted:
            return win, result
        if accepted and first_accepted is None:
            first_accepted = (win, result)
    if first_accepted:
        return first_accepted
    # Last resort: first window
    win = windows[0]
    result = pipeline.predict(win.ppg, win.acc, apply_filter=True)
    return win, result


def _estimate_hr(ppg: np.ndarray, fs: int = FS_PPG) -> float | None:
    """Estimate heart rate from PPG peak detection."""
    from scipy.signal import find_peaks
    ppg = np.asarray(ppg, dtype=np.float64).flatten()
    peaks, _ = find_peaks(ppg, distance=int(fs * 0.4))
    n_peaks = len(peaks)
    if n_peaks < 2:
        return None
    duration_s = len(ppg) / fs
    return round(float(n_peaks / duration_s * 60.0), 1)


def _build_interpretation(cls: str, accepted: bool, action: str,
                           filter_name: str, raw_snr: float,
                           filt_snr: float | None) -> str:
    """Generate a short text interpretation for the dashboard."""
    lines = []
    if accepted:
        snr_info = ""
        if filt_snr is not None:
            delta = filt_snr - raw_snr
            snr_info = f" SNR: {raw_snr:.1f} → {filt_snr:.1f} dB (Δ{delta:+.1f})"
        lines.append(
            f"[ACCEPTED]  Predicted class: {cls}.{snr_info}"
        )
        if filter_name == "no_filter":
            lines.append("No filtering was needed; signal quality is sufficient.")
        else:
            lines.append(
                f"Applied {filter_name.replace('_', ' ')} to reduce noise."
            )
        if cls == "High Noise":
            lines.append(
                "WARNING: High noise may degrade downstream HR estimation."
            )
    else:
        lines.append(
            f"[REJECTED]  Window discarded — quality class: {cls}."
        )
        lines.append(
            "Signal quality is too poor for reliable analysis. "
            "Window will not be used in HR estimation."
        )
    return "\n".join(lines)


def _make_dashboard(win, result: dict, raw_snr: float,
                    filt_snr: float | None, hr_est: float | None) -> plt.Figure:
    apply_thesis_style()

    cls = result["predicted_class"]
    probs = result["probabilities"]
    dec = result["decision"]
    accepted = dec.get("accept_window", False)
    filter_name = dec.get("filter", "n/a")
    action = dec.get("action", "n/a")

    filter_result = result.get("filter_result", {})
    ppg_raw = win.ppg.astype(np.float64).flatten()
    ppg_filt = filter_result.get("filtered_signal")
    t = time_axis(len(ppg_raw))

    color_cls = CLASS_COLORS.get(cls, "#555555")
    interpretation = _build_interpretation(
        cls, accepted, action, filter_name, raw_snr, filt_snr
    )

    # ── Layout ──────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor("#f8f9fa")

    gs = gridspec.GridSpec(
        3, 3,
        figure=fig,
        hspace=0.45,
        wspace=0.35,
        left=0.06, right=0.97,
        top=0.90, bottom=0.08,
    )

    # ── Header ──────────────────────────────────────────────────────────
    fig.text(
        0.5, 0.96,
        f"Digital Twin Dashboard — Subject {win.subject_id}, "
        f"Window {win.window_id}  (t = {win.start_time:.1f}–{win.end_time:.1f} s)",
        ha="center", va="top", fontsize=14, fontweight="bold", color="#2c3e50",
    )

    status_color = "#27ae60" if accepted else "#c0392b"
    status_text = f"{'ACCEPTED' if accepted else 'REJECTED'}  |  {action.upper()}"
    fig.text(
        0.5, 0.92,
        status_text,
        ha="center", va="top", fontsize=13, fontweight="bold",
        color=status_color,
    )

    # ── Panel 1: Raw PPG ────────────────────────────────────────────────
    ax_raw = fig.add_subplot(gs[0, :2])
    ax_raw.plot(t, ppg_raw, color="#7f8c8d", lw=1.0, alpha=0.9, label="Raw PPG")
    ax_raw.set_title("Raw PPG Signal", fontsize=11, fontweight="bold")
    ax_raw.set_xlabel("Time (s)")
    ax_raw.set_ylabel("Amplitude")
    ax_raw.legend(loc="upper right", fontsize=9)

    # ── Panel 2: Filtered PPG (or rejection notice) ─────────────────────
    ax_filt = fig.add_subplot(gs[1, :2])
    if ppg_filt is not None and accepted:
        ax_filt.plot(t, ppg_raw, color="#bdc3c7", lw=0.8, alpha=0.7, label="Raw")
        ax_filt.plot(t, ppg_filt, color=color_cls, lw=1.5, label=f"Filtered ({filter_name})")
        ax_filt.legend(loc="upper right", fontsize=9)
    else:
        ax_filt.plot(t, ppg_raw, color="#e74c3c", lw=1.0, alpha=0.8)
        ax_filt.text(
            t[len(t) // 2], np.nanmean(ppg_raw),
            "SIGNAL REJECTED — UNUSABLE",
            ha="center", va="center", fontsize=14,
            color="#c0392b", fontweight="bold", alpha=0.8,
        )
    ax_filt.set_title(
        f"Filtered PPG — Filter: {filter_name.replace('_', ' ')}",
        fontsize=11, fontweight="bold",
    )
    ax_filt.set_xlabel("Time (s)")
    ax_filt.set_ylabel("Amplitude")

    # ── Panel 3: Class probabilities ────────────────────────────────────
    ax_prob = fig.add_subplot(gs[0, 2])
    class_names = list(probs.keys())
    prob_vals = list(probs.values())
    bar_colors = [CLASS_COLORS.get(c, "#aaa") for c in class_names]
    bars = ax_prob.barh(class_names, prob_vals, color=bar_colors, alpha=0.85,
                         edgecolor="black", linewidth=0.5)
    for bar, val in zip(bars, prob_vals):
        ax_prob.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                     f"{val:.3f}", va="center", fontsize=9)
    ax_prob.set_xlim(0, 1.1)
    ax_prob.set_xlabel("Probability")
    ax_prob.set_title("Class Probabilities", fontsize=11, fontweight="bold")

    # Highlight predicted class bar
    for bar, cls_name in zip(bars, class_names):
        if cls_name == cls:
            bar.set_edgecolor("#2c3e50")
            bar.set_linewidth(2.5)

    # ── Panel 4: Metrics summary ─────────────────────────────────────────
    ax_metrics = fig.add_subplot(gs[1, 2])
    ax_metrics.axis("off")

    snr_filt_str = f"{filt_snr:.2f} dB" if filt_snr is not None else "N/A (rejected)"
    snr_delta_str = (
        f"{filt_snr - raw_snr:+.2f} dB" if filt_snr is not None else "—"
    )
    hr_str = f"{hr_est:.0f} BPM" if hr_est is not None else "insufficient peaks"

    metrics_text = (
        f"Quality Metrics\n"
        f"{'─' * 28}\n"
        f"Predicted class:    {cls}\n"
        f"Decision:           {action}\n"
        f"Filter applied:     {filter_name}\n"
        f"Confidence:         {max(probs.values()):.3f}\n"
        f"{'─' * 28}\n"
        f"Raw SNR:            {raw_snr:.2f} dB\n"
        f"Filtered SNR:       {snr_filt_str}\n"
        f"SNR improvement:    {snr_delta_str}\n"
        f"Est. Heart Rate:    {hr_str}\n"
        f"Window:             {win.window_id}\n"
        f"Time span:          {win.start_time:.1f} – {win.end_time:.1f} s\n"
        f"Signal length:      {len(ppg_raw)} samples\n"
    )

    ax_metrics.text(
        0.05, 0.95, metrics_text,
        transform=ax_metrics.transAxes,
        fontsize=9, verticalalignment="top",
        fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#ecf0f1", alpha=0.8),
    )
    ax_metrics.set_title("System State", fontsize=11, fontweight="bold")

    # ── Panel 5: System interpretation text ─────────────────────────────
    ax_interp = fig.add_subplot(gs[2, :])
    ax_interp.axis("off")
    ax_interp.text(
        0.02, 0.85, "System Interpretation:",
        transform=ax_interp.transAxes,
        fontsize=11, fontweight="bold", color="#2c3e50",
    )
    ax_interp.text(
        0.02, 0.45, interpretation,
        transform=ax_interp.transAxes,
        fontsize=10, verticalalignment="center",
        color="#2c3e50",
        bbox=dict(boxstyle="round,pad=0.5", facecolor=color_cls + "22", alpha=0.9,
                  edgecolor=color_cls, linewidth=1.5),
        wrap=True,
    )

    return fig


def run() -> dict:
    ensure_output_dirs()
    t0 = time.time()

    print(f"[Exp 07] Loading raw windows for subject {SUBJECT}…")
    windows = load_subject_windows(SUBJECT)
    print(f"[Exp 07] {len(windows)} windows loaded.")

    print("[Exp 07] Loading inference pipeline…")
    pipeline = PPGInferencePipeline(model_path=MODEL_PATH)

    print(f"[Exp 07] Searching for a {'/'.join(PREFERRED_CLASSES)} window…")
    win, result = _find_target_window(pipeline, windows)
    cls = result["predicted_class"]
    print(f"[Exp 07] Selected window {win.window_id}: {cls}")

    # Compute metrics
    ppg_raw = win.ppg.astype(np.float64).flatten()
    raw_snr = compute_snr_simple(ppg_raw)

    filter_result = result.get("filter_result", {})
    ppg_filt = filter_result.get("filtered_signal")
    filt_snr = compute_snr_simple(ppg_filt) if ppg_filt is not None else None

    hr_est = _estimate_hr(ppg_filt if ppg_filt is not None else ppg_raw)

    # Build JSON report
    dec = result["decision"]
    accepted = dec.get("accept_window", False)
    filter_name = dec.get("filter", "n/a")

    json_path = METRICS_DIR / "experiment_07_digital_twin_snapshot.json"
    save_json({
        "experiment": "07_digital_twin_snapshot",
        "subject": SUBJECT,
        "window_id": int(win.window_id),
        "start_time": float(win.start_time),
        "end_time": float(win.end_time),
        "predicted_class": cls,
        "probabilities": result["probabilities"],
        "decision": {k: v for k, v in dec.items()
                     if k not in ("probabilities",)},
        "accepted": accepted,
        "selected_filter": filter_name,
        "raw_snr_db": round(raw_snr, 4),
        "filtered_snr_db": round(filt_snr, 4) if filt_snr is not None else None,
        "snr_delta_db": (
            round(filt_snr - raw_snr, 4) if filt_snr is not None else None
        ),
        "estimated_hr_bpm": hr_est,
        "runtime_seconds": round(time.time() - t0, 2),
    }, json_path)

    print("[Exp 07] Generating dashboard figure…")
    fig = _make_dashboard(win, result, raw_snr, filt_snr, hr_est)

    fig_path = FIGURES_DIR / "experiment_07_digital_twin_snapshot.png"
    fig.savefig(fig_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    runtime = round(time.time() - t0, 2)
    print(f"[Exp 07] Done in {runtime}s.")
    print(f"  Window {win.window_id}: class={cls}, filter={filter_name}")
    print(f"  Raw SNR: {raw_snr:.2f} dB → Filtered SNR: {filt_snr:.2f} dB" if filt_snr else "")

    return {
        "status": "success",
        "outputs": [str(json_path), str(fig_path)],
        "runtime_seconds": runtime,
        "selected_window": win.window_id,
        "predicted_class": cls,
    }


if __name__ == "__main__":
    run()
