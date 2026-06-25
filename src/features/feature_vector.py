from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class FeatureVector:
    """
    Represents extracted features for one SignalWindow.

    PPG and ACC features are model input candidates.
    quality_features are diagnostic/label-generation features.
    quality_class is exported as target_class.
    """

    subject_id: str
    window_id: int

    start_time: float
    end_time: float
    duration: float

    mean_hr_reference: float
    dominant_activity: float

    ppg_features: Dict[str, float] = field(default_factory=dict)
    acc_features: Dict[str, float] = field(default_factory=dict)
    quality_features: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        output = {
            "subject_id": self.subject_id,
            "window_id": self.window_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration": self.duration,
            "mean_hr_reference": self.mean_hr_reference,
            "dominant_activity": self.dominant_activity,
        }

        for key, value in self.ppg_features.items():
            output[f"ppg_{key}"] = value

        for key, value in self.acc_features.items():
            output[f"acc_{key}"] = value

        for key, value in self.quality_features.items():
            if key == "quality_class":
                output["target_class"] = value
            else:
                output[f"quality_{key}"] = value

        return output

    def feature_names(self) -> List[str]:
        names = []

        names.extend([f"ppg_{key}" for key in self.ppg_features.keys()])
        names.extend([f"acc_{key}" for key in self.acc_features.keys()])

        for key in self.quality_features.keys():
            if key != "quality_class":
                names.append(f"quality_{key}")

        return names

    def feature_count(self) -> int:
        return len(self.feature_names())

    def summary(self) -> Dict[str, Any]:
        target_class = self.quality_features.get("quality_class")

        return {
            "subject_id": self.subject_id,
            "window_id": self.window_id,
            "feature_count": self.feature_count(),
            "mean_hr_reference": self.mean_hr_reference,
            "dominant_activity": self.dominant_activity,
            "target_class": target_class,
        }