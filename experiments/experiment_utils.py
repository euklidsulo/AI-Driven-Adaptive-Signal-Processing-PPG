"""
Shared utilities for the thesis experimental layer.

All experiment scripts import from this module to avoid duplication.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features.quality_features import QualityFeatureExtractor
from src.ml.ml_utils import CLASS_NAMES, load_model_bundle, prepare_xy
from src.segmentation.windowing import create_windows_for_subject

# ── Paths ─────────────────────────────────────────────────────────────────
MODEL_PATH  = ROOT / "results" / "models" / "random_forest.pkl"
TEST_CSV    = ROOT / "results" / "tables" / "test.csv"
TRAIN_CSV   = ROOT / "results" / "tables" / "train.csv"
METRICS_DIR = ROOT / "results" / "metrics"
FIGURES_DIR = ROOT / "results" / "figures"
DATA_DIR    = str(ROOT / "data" / "ppg_dalia")

TEST_SUBJECTS = ["S3", "S6", "S8"]
FS_PPG = 64
FS_ACC = 32

# ── Visual constants ───────────────────────────────────────────────────────
CLASS_COLORS = {
    "Good":           "#2ecc71",
    "Moderate Noise": "#f39c12",
    "High Noise":     "#e74c3c",
    "Unusable":       "#95a5a6",
}

FILTER_COLORS = {
    "no_filter":           "#3498db",
    "butterworth_bandpass":"#9b59b6",
    "moving_average":      "#e67e22",
    "median_filter":       "#1abc9c",
    "adaptive_lms":        "#e74c3c",
    "ai_selected_filter":  "#2c3e50",
}


# ── Directory helpers ──────────────────────────────────────────────────────

def ensure_output_dirs() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def save_json(data: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


# ── Data loading ──────────────────────────────────────────────────────────

def load_bundle() -> Dict:
    """Load the trained model bundle from the canonical path."""
    return load_model_bundle(MODEL_PATH)


def load_test_csv() -> pd.DataFrame:
    return pd.read_csv(TEST_CSV)


def load_train_csv() -> pd.DataFrame:
    return pd.read_csv(TRAIN_CSV)


def load_subject_windows(subject_id: str) -> list:
    """Load all raw SignalWindow objects for one subject."""
    return create_windows_for_subject(subject_id, data_dir=DATA_DIR)


def build_window_lookup(windows: list) -> Dict[int, object]:
    """Build {window_id: SignalWindow} dict for fast access."""
    return {w.window_id: w for w in windows}


# ── Signal quality metrics ─────────────────────────────────────────────────

def compute_signal_quality(ppg: np.ndarray, acc: np.ndarray) -> Dict:
    """Compute SQI, SNR, and peak count for a PPG/ACC window pair."""
    qfe = QualityFeatureExtractor(fs_ppg=FS_PPG, fs_acc=FS_ACC)
    feats = qfe.extract(ppg, acc)
    return {
        "sqi":  round(float(feats["sqi"]), 4),
        "snr":  round(float(feats["snr"]), 4),
        "num_peaks": int(feats["num_peaks_quality"]),
    }


def compute_snr_simple(ppg: np.ndarray) -> float:
    """
    Simple band-ratio SNR estimate (same formula used in QualityFeatureExtractor).
    Can be applied to a filtered signal without requiring ACC.
    """
    from scipy.signal import periodogram
    ppg = np.asarray(ppg, dtype=np.float64).flatten()
    freq, power = periodogram(ppg, fs=FS_PPG)
    hr_band = (freq >= 0.7) & (freq <= 3.0)
    total_power = np.sum(power) + 1e-12
    hr_band_power = np.sum(power[hr_band])
    noise_power = total_power - hr_band_power + 1e-12
    return float(10 * np.log10((hr_band_power + 1e-12) / noise_power))


def count_peaks(ppg: np.ndarray, fs: int = FS_PPG) -> int:
    """Count cardiac peaks in a PPG window."""
    from scipy.signal import find_peaks
    ppg = np.asarray(ppg, dtype=np.float64).flatten()
    peaks, _ = find_peaks(ppg, distance=int(fs * 0.4))
    return int(len(peaks))


# ── Matplotlib helpers ─────────────────────────────────────────────────────

def apply_thesis_style() -> None:
    """Set global matplotlib rcParams for thesis-quality plots."""
    plt.rcParams.update({
        "figure.dpi": 150,
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.5,
    })


def time_axis(n_samples: int, fs: int = FS_PPG) -> np.ndarray:
    """Return a time axis in seconds for a signal of n_samples at fs Hz."""
    return np.arange(n_samples) / fs
