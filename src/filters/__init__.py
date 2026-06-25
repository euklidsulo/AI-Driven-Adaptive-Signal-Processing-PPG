"""
src.filters — Adaptive signal filtering for PPG quality management.

Public API:
    apply_filter_by_decision  — main entry point: filter by DecisionEngine output
    butterworth_bandpass       — Butterworth zero-phase bandpass
    adaptive_lms_filter        — LMS adaptive motion-artifact canceller
    moving_average_filter      — uniform moving average smoother
    median_filter              — 1-D median de-spiking filter
"""

from src.filters.adaptive_lms import adaptive_lms_filter
from src.filters.butterworth import butterworth_bandpass
from src.filters.filter_pipeline import apply_filter_by_decision
from src.filters.median_filter import median_filter
from src.filters.moving_average import moving_average_filter

__all__ = [
    "apply_filter_by_decision",
    "butterworth_bandpass",
    "adaptive_lms_filter",
    "moving_average_filter",
    "median_filter",
]
