"""
Moving average filter for PPG signal smoothing.

A lightweight zero-phase causal smoother used internally as a
fallback baseline removal step. Not the primary adaptive filter.
"""

import numpy as np


DEFAULT_WINDOW_SIZE = 5


def moving_average_filter(
    ppg: np.ndarray,
    window_size: int = DEFAULT_WINDOW_SIZE,
) -> np.ndarray:
    """
    Apply a symmetric moving average (uniform convolution) to a PPG signal.

    Uses np.convolve with mode='same' so the output length equals the input
    length. Edge samples are handled by the 'same' padding behaviour of
    np.convolve (implicitly zero-padded at boundaries).

    Args:
        ppg:         1-D PPG signal array.
        window_size: Number of samples in the averaging window. Must be ≥ 1.
                     Both odd and even values are accepted; odd values give a
                     symmetric kernel.

    Returns:
        Smoothed PPG array of the same length as the input.

    Raises:
        ValueError: If the input is empty or window_size is invalid.
    """
    ppg = np.asarray(ppg, dtype=np.float64).flatten()

    if ppg.size == 0:
        raise ValueError("PPG signal is empty.")

    if window_size < 1:
        raise ValueError(f"window_size must be ≥ 1. Got {window_size}.")

    if window_size == 1:
        return ppg.copy()

    # Clamp window size to signal length
    window_size = min(window_size, ppg.size)

    kernel = np.ones(window_size, dtype=np.float64) / window_size
    filtered = np.convolve(ppg, kernel, mode="same")

    return filtered.astype(ppg.dtype)
