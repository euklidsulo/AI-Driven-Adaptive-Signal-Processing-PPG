from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class SignalWindow:
    """
    Represents one synchronized time window from the PPG-DaLiA dataset.

    Each window contains:
    - Wrist PPG/BVP segment
    - Wrist accelerometer segment
    - HR reference segment
    - Activity segment
    - Metadata needed for later processing
    """

    subject_id: str
    window_id: int

    start_time: float
    end_time: float
    duration: float

    start_sample_ppg: int
    end_sample_ppg: int

    ppg: np.ndarray
    acc: np.ndarray
    hr_reference: np.ndarray
    activity: np.ndarray

    fs_ppg: int = 64
    fs_acc: int = 32
    fs_hr: int = 2
    fs_activity: int = 4

    features: Optional[Dict[str, Any]] = None
    signal_quality_class: Optional[str] = None
    confidence_score: Optional[float] = None
    decision: Optional[str] = None
    selected_filter: Optional[str] = None
    filtered_ppg: Optional[np.ndarray] = None
    hr_estimated: Optional[float] = None
    metrics: Dict[str, Any] = field(default_factory=dict)

    def mean_hr_reference(self) -> float:
        """
        Returns the mean HR reference value for the window.
        """
        if self.hr_reference is None or len(self.hr_reference) == 0:
            return float("nan")

        return float(np.nanmean(self.hr_reference))

    def dominant_activity(self) -> float:
        """
        Returns the most frequent activity label in the window.
        """
        if self.activity is None or len(self.activity) == 0:
            return float("nan")

        values, counts = np.unique(self.activity, return_counts=True)
        return float(values[np.argmax(counts)])

    def is_valid(self) -> bool:
        """
        Basic validation of the window.
        """
        if self.ppg is None or len(self.ppg) == 0:
            return False

        if self.acc is None or len(self.acc) == 0:
            return False

        if self.hr_reference is None or len(self.hr_reference) == 0:
            return False

        if np.isnan(self.ppg).any():
            return False

        if np.isnan(self.acc).any():
            return False

        return True

    def summary(self) -> Dict[str, Any]:
        """
        Returns a compact dictionary summary of the window.
        Useful for debugging and exporting metadata.
        """
        return {
            "subject_id": self.subject_id,
            "window_id": self.window_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration": self.duration,
            "ppg_shape": self.ppg.shape,
            "acc_shape": self.acc.shape,
            "hr_reference_shape": self.hr_reference.shape,
            "activity_shape": self.activity.shape,
            "mean_hr_reference": self.mean_hr_reference(),
            "dominant_activity": self.dominant_activity(),
            "is_valid": self.is_valid(),
            "signal_quality_class": self.signal_quality_class,
            "confidence_score": self.confidence_score,
            "decision": self.decision,
            "selected_filter": self.selected_filter,
            "hr_estimated": self.hr_estimated,
        }