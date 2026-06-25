"""
Butterworth bandpass filter for PPG signal conditioning.

Used for Moderate Noise windows where a frequency-domain bandpass
is sufficient to remove out-of-band interference without requiring
an adaptive noise reference.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt


# -------------------------------------------------------
# Default filter parameters
# -------------------------------------------------------

DEFAULT_LOWCUT = 0.5    # Hz — minimum plausible HR: ~30 BPM
DEFAULT_HIGHCUT = 8.0   # Hz — maximum plausible HR: ~480 BPM (generous ceiling)
DEFAULT_ORDER = 4       # Butterworth order (higher → sharper roll-off, less stable)


def butterworth_bandpass(
    ppg: np.ndarray,
    fs: int = 64,
    lowcut: float = DEFAULT_LOWCUT,
    highcut: float = DEFAULT_HIGHCUT,
    order: int = DEFAULT_ORDER,
) -> np.ndarray:
    """
    Apply a zero-phase Butterworth bandpass filter to a PPG window.

    Uses second-order sections (SOS) for numerical stability and
    sosfiltfilt for zero-phase (forward-backward) filtering.

    Args:
        ppg:     1-D PPG signal array.
        fs:      Sampling frequency in Hz.
        lowcut:  Lower cutoff frequency in Hz.
        highcut: Upper cutoff frequency in Hz.
        order:   Filter order (each direction, so effective order is 2×order).

    Returns:
        Filtered PPG array of the same length as the input.

    Raises:
        ValueError: If input is empty, too short, or cutoff frequencies are invalid.
    """
    ppg = np.asarray(ppg, dtype=np.float64).flatten()

    if ppg.size == 0:
        raise ValueError("PPG signal is empty.")

    nyquist = fs / 2.0
    if not (0 < lowcut < highcut < nyquist):
        raise ValueError(
            f"Invalid cutoff frequencies: lowcut={lowcut}, highcut={highcut}, "
            f"nyquist={nyquist:.1f}. Require 0 < lowcut < highcut < nyquist."
        )

    # sosfiltfilt requires padlen >= 3 * max(filter order denominator degree).
    # For a bandpass of order k, SOS has 2*k second-order sections → padlen = 3 * 2*order + 1.
    # Conservative minimum: 3 * order * 2 = 6 * order samples on each side.
    min_samples_needed = 3 * order * 2 + 1

    if ppg.size < min_samples_needed:
        # Window too short — return original signal unchanged (safe fallback).
        return ppg.copy()

    low = lowcut / nyquist
    high = highcut / nyquist

    sos = butter(order, [low, high], btype="bandpass", output="sos")
    filtered = sosfiltfilt(sos, ppg)

    return filtered.astype(ppg.dtype)
