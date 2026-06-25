"""
Median filter for PPG signal de-spiking.

Effective against impulsive noise (sudden spike artifacts) that a
linear filter cannot remove without distorting the cardiac waveform.
"""

import numpy as np
from scipy.ndimage import median_filter as _scipy_median_filter


DEFAULT_KERNEL_SIZE = 5


def median_filter(
    ppg: np.ndarray,
    kernel_size: int = DEFAULT_KERNEL_SIZE,
) -> np.ndarray:
    """
    Apply a 1-D median filter to a PPG signal.

    Uses scipy.ndimage.median_filter with mode='reflect' so boundary
    samples are handled by mirror-padding — no edge artefacts and the
    output length equals the input length.

    Args:
        ppg:         1-D PPG signal array.
        kernel_size: Sliding window size in samples. Must be a positive odd
                     integer. Even values are rounded up to the next odd integer.

    Returns:
        Filtered PPG array of the same length as the input.

    Raises:
        ValueError: If the input is empty or kernel_size is invalid.
    """
    ppg = np.asarray(ppg, dtype=np.float64).flatten()

    if ppg.size == 0:
        raise ValueError("PPG signal is empty.")

    if kernel_size < 1:
        raise ValueError(f"kernel_size must be ≥ 1. Got {kernel_size}.")

    # Enforce odd kernel size for symmetric window
    if kernel_size % 2 == 0:
        kernel_size += 1

    # Clamp to signal length (must stay odd after clamping)
    kernel_size = min(kernel_size, ppg.size)
    if kernel_size % 2 == 0:
        kernel_size = max(1, kernel_size - 1)

    filtered = _scipy_median_filter(ppg, size=kernel_size, mode="reflect")

    return filtered.astype(ppg.dtype)
