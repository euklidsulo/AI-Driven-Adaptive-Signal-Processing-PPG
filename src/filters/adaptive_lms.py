"""
Adaptive LMS (Least Mean Squares) filter for motion artifact removal from PPG.

Architecture (when ACC is available):
  Primary input  d[n] = PPG signal (desired cardiac signal + motion artifact)
  Reference      x[n] = ACC magnitude (correlated with motion artifact)
  Noise estimate y[n] = w^T · x[n-M+1 : n+1]
  Output (clean) e[n] = d[n] − y[n]

The LMS update rule:  w[n+1] = w[n] + 2·μ·e[n]·x_buf[n]

Convergence condition: μ < 1 / (M · E[||x||²])
After normalising x to unit variance, E[||x||²] ≈ M, so μ < 1/M².
With M=8, the upper bound is ≈ 0.0156; the default μ=0.005 provides
a comfortable stability margin.

Fallback (when ACC is unavailable):
A gentle Butterworth lowpass at 10 Hz removes high-frequency noise
while preserving the cardiac band (0.5–8 Hz). This is intentionally
conservative — it removes less than the full LMS would.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt


# -------------------------------------------------------
# Default parameters
# -------------------------------------------------------

DEFAULT_MU = 0.005          # LMS step size (learning rate)
DEFAULT_FILTER_ORDER = 8    # Number of adaptive filter taps
FALLBACK_LOWPASS_HZ = 10.0  # Cutoff for the acc-missing fallback


def adaptive_lms_filter(
    ppg: np.ndarray,
    acc: np.ndarray | None = None,
    mu: float = DEFAULT_MU,
    filter_order: int = DEFAULT_FILTER_ORDER,
    fs_ppg: int = 64,
    fs_acc: int = 32,
) -> np.ndarray:
    """
    Apply an adaptive LMS filter to remove motion artifacts from PPG.

    Args:
        ppg:          1-D PPG signal (primary input), shape (N_ppg,).
        acc:          3-axis ACC array, shape (N_acc, 3), or None.
                      When provided, the ACC magnitude is used as the
                      reference noise signal.
        mu:           LMS step size. Smaller values → slower but safer.
        filter_order: Number of adaptive filter taps (M).
        fs_ppg:       PPG sampling frequency (Hz).
        fs_acc:       ACC sampling frequency (Hz).

    Returns:
        Filtered PPG array of the same length as the input.

    Raises:
        ValueError: If the PPG array is empty, or ACC has an unexpected shape.
    """
    ppg = np.asarray(ppg, dtype=np.float64).flatten()

    if ppg.size == 0:
        raise ValueError("PPG signal is empty.")

    n_ppg = ppg.size

    # ------------------------------------------------------------------
    # Build reference signal
    # ------------------------------------------------------------------
    if acc is not None:
        acc = np.asarray(acc, dtype=np.float64)
        if acc.ndim != 2 or acc.shape[1] != 3:
            raise ValueError(
                f"ACC must have shape (N, 3). Got {acc.shape}."
            )

        magnitude = np.sqrt(np.sum(acc ** 2, axis=1))

        # Upsample ACC magnitude from fs_acc to fs_ppg by linear interpolation
        if len(magnitude) != n_ppg:
            reference = np.interp(
                np.linspace(0.0, 1.0, n_ppg),
                np.linspace(0.0, 1.0, len(magnitude)),
                magnitude,
            )
        else:
            reference = magnitude.copy()

        # Normalise to zero mean and unit variance for stable LMS
        ref_mean = np.mean(reference)
        ref_std = np.std(reference)

        if ref_std < 1e-10:
            # ACC is essentially static — no motion artifact to remove
            return ppg.copy()

        reference = (reference - ref_mean) / ref_std

        return _run_lms(ppg, reference, mu=mu, filter_order=filter_order)

    else:
        # Fallback: gentle lowpass smoothing when no ACC is available
        return _lowpass_fallback(ppg, fs=fs_ppg, cutoff=FALLBACK_LOWPASS_HZ)


# -------------------------------------------------------
# Internal helpers
# -------------------------------------------------------

def _run_lms(
    primary: np.ndarray,
    reference: np.ndarray,
    mu: float,
    filter_order: int,
) -> np.ndarray:
    """
    Core LMS iteration on pre-validated, normalised inputs.

    The reference is zero-padded at the start so that the first M−1
    samples have a valid (zero-filled) delay line.
    """
    M = filter_order
    n_samples = len(primary)

    # Zero-pad the reference to provide M−1 samples of "history" at n=0
    ref_padded = np.concatenate([np.zeros(M - 1), reference])

    weights = np.zeros(M, dtype=np.float64)
    output = np.empty(n_samples, dtype=np.float64)

    for n in range(n_samples):
        # Input vector: most-recent sample first
        x_buf = ref_padded[n: n + M][::-1]

        # Noise estimate
        noise_hat = np.dot(weights, x_buf)

        # Error (cleaned PPG sample)
        error = primary[n] - noise_hat

        # Normalised LMS weight update (NLMS variant for extra stability)
        norm_factor = np.dot(x_buf, x_buf) + 1e-10
        weights = weights + (2.0 * mu / norm_factor) * error * x_buf

        output[n] = error

    return output


def _lowpass_fallback(
    ppg: np.ndarray,
    fs: int,
    cutoff: float,
) -> np.ndarray:
    """
    Conservative Butterworth lowpass used when ACC is not available.

    Removes high-frequency noise above `cutoff` Hz while keeping the
    full cardiac band intact.
    """
    nyquist = fs / 2.0
    cutoff = min(cutoff, nyquist * 0.95)  # stay safely below Nyquist

    # sosfiltfilt needs enough samples for padding
    min_samples = 15
    if len(ppg) < min_samples:
        return ppg.copy()

    sos = butter(4, cutoff / nyquist, btype="low", output="sos")
    return sosfiltfilt(sos, ppg)
