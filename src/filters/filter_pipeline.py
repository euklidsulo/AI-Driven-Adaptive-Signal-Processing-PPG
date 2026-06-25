"""
Adaptive filter pipeline for PPG signal quality management.

Receives a PPG window and a DecisionEngine decision dict, then applies
the correct filtering strategy and returns a structured result.

Decision → filter mapping:
  no_filter          → pass through unchanged
  butterworth_bandpass → Butterworth zero-phase bandpass (0.5–8 Hz)
  adaptive_lms       → LMS motion-artifact cancellation using ACC
  discard_window /
  reject_window      → window rejected, no output signal
"""

from typing import Any, Dict, Optional

import numpy as np

from src.filters.adaptive_lms import adaptive_lms_filter
from src.filters.butterworth import butterworth_bandpass

# Set of filter identifiers that indicate the window should be discarded
_REJECT_FILTERS = {"discard_window", "reject_window"}

# Recognised filter names and their human-readable descriptions
FILTER_DESCRIPTIONS: Dict[str, str] = {
    "no_filter": "No filter applied. Signal returned as-is.",
    "butterworth_bandpass": "Zero-phase Butterworth bandpass (0.5–8 Hz).",
    "adaptive_lms": "LMS adaptive motion-artifact canceller using ACC reference.",
    "discard_window": "Window rejected — signal quality too poor.",
    "reject_window": "Window rejected — signal quality too poor.",
}


def apply_filter_by_decision(
    ppg: np.ndarray,
    decision: Dict[str, Any],
    acc: Optional[np.ndarray] = None,
    fs: int = 64,
) -> Dict[str, Any]:
    """
    Apply the filter specified by a DecisionEngine result to a PPG window.

    Args:
        ppg:      1-D raw PPG signal array.
        decision: Dict returned by DecisionEngine.decide() or make_decision().
                  Must contain at least "filter" and "accept_window" keys.
        acc:      Optional 2-D ACC array, shape (N, 3), used by adaptive_lms.
                  If None and the selected filter is adaptive_lms, the LMS
                  falls back to a gentle lowpass smoother.
        fs:       PPG sampling frequency in Hz.

    Returns:
        Dict with the following keys:
          raw_signal      (np.ndarray)  — original unmodified PPG
          filtered_signal (np.ndarray | None) — filtered PPG, or None if rejected
          filter_name     (str)         — filter identifier that was applied
          accepted        (bool)        — False if the window was rejected
          reason          (str)         — human-readable explanation
          metadata        (dict)        — signal lengths, length_preserved flag
    """
    ppg = np.asarray(ppg, dtype=np.float64).flatten()
    raw_signal = ppg.copy()

    filter_name = decision.get("filter", "no_filter")
    accept_window = decision.get("accept_window", True)
    reason = decision.get("reason", "")

    # -------------------------------------------------------
    # Reject path
    # -------------------------------------------------------
    if not accept_window or filter_name in _REJECT_FILTERS:
        return {
            "raw_signal": raw_signal,
            "filtered_signal": None,
            "filter_name": filter_name,
            "accepted": False,
            "reason": reason,
            "metadata": {
                "input_length": int(raw_signal.size),
                "output_length": None,
                "length_preserved": None,
                "filter_applied": False,
            },
        }

    # -------------------------------------------------------
    # Accept path — apply selected filter
    # -------------------------------------------------------
    filtered_signal: np.ndarray
    applied_filter = filter_name

    if filter_name == "no_filter":
        filtered_signal = raw_signal.copy()

    elif filter_name == "butterworth_bandpass":
        filtered_signal = butterworth_bandpass(ppg, fs=fs)

    elif filter_name == "adaptive_lms":
        filtered_signal = adaptive_lms_filter(ppg, acc=acc, fs_ppg=fs)

    else:
        # Unknown filter identifier — log and pass through unchanged
        filtered_signal = raw_signal.copy()
        applied_filter = "no_filter"
        reason = (
            f"Unknown filter '{filter_name}' — passed through unchanged. "
            + reason
        )

    length_preserved = int(raw_signal.size) == int(filtered_signal.size)

    return {
        "raw_signal": raw_signal,
        "filtered_signal": filtered_signal,
        "filter_name": applied_filter,
        "accepted": True,
        "reason": reason,
        "metadata": {
            "input_length": int(raw_signal.size),
            "output_length": int(filtered_signal.size),
            "length_preserved": length_preserved,
            "filter_applied": applied_filter != "no_filter",
        },
    }
