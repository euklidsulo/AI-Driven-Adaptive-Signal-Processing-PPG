import sys
from pathlib import Path
from typing import List

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT_DIR))

from src.features.acc_features import ACCFeatureExtractor
from src.features.feature_vector import FeatureVector
from src.features.ppg_features import PPGFeatureExtractor
from src.features.quality_features import QualityFeatureExtractor
from src.segmentation.window import SignalWindow
from src.segmentation.windowing import create_windows_for_subject


class FeatureExtractor:
    """
    Extracts PPG, ACC and quality-related diagnostic features.

    Important:
    quality_features may be used to generate target_class.
    Therefore, features with prefix quality_* should be treated as
    diagnostic/labeling features and should not automatically be used
    for ML training.
    """

    def __init__(self):
        self.ppg_extractor = PPGFeatureExtractor(fs=64)
        self.acc_extractor = ACCFeatureExtractor(fs=32)
        self.quality_extractor = QualityFeatureExtractor()

    def extract_from_window(self, window: SignalWindow) -> FeatureVector:
        ppg_features = self.ppg_extractor.extract(window.ppg)
        acc_features = self.acc_extractor.extract(window.acc)

        estimated_hr = ppg_features.get("estimated_hr", None)
        mean_hr_reference = window.mean_hr_reference()

        quality_features = self.quality_extractor.extract(
            ppg=window.ppg,
            acc=window.acc,
            estimated_hr=estimated_hr,
            hr_reference=mean_hr_reference,
        )

        if "quality_class" not in quality_features:
            raise ValueError(
                f"Missing quality_class for subject={window.subject_id}, "
                f"window={window.window_id}"
            )

        feature_vector = FeatureVector(
            subject_id=window.subject_id,
            window_id=window.window_id,
            start_time=window.start_time,
            end_time=window.end_time,
            duration=window.duration,
            mean_hr_reference=mean_hr_reference,
            dominant_activity=window.dominant_activity(),
            ppg_features=ppg_features,
            acc_features=acc_features,
            quality_features=quality_features,
        )

        window.features = feature_vector.to_dict()
        window.signal_quality_class = quality_features.get("quality_class")
        window.confidence_score = quality_features.get("confidence_score")

        return feature_vector

    def extract_from_windows(self, windows: List[SignalWindow]) -> List[FeatureVector]:
        feature_vectors = []

        for window in windows:
            try:
                feature_vector = self.extract_from_window(window)
                feature_vectors.append(feature_vector)
            except Exception as exc:
                print(
                    f"Skipping window due to feature extraction error: "
                    f"subject={window.subject_id}, "
                    f"window={window.window_id}, "
                    f"error={exc}"
                )

        return feature_vectors

    def to_dataframe(self, feature_vectors: List[FeatureVector]) -> pd.DataFrame:
        if not feature_vectors:
            raise ValueError("No feature vectors available to convert to DataFrame.")

        rows = [fv.to_dict() for fv in feature_vectors]
        df = pd.DataFrame(rows)

        if "target_class" not in df.columns:
            raise ValueError(
                "target_class was not created. "
                "Check FeatureVector.to_dict() and QualityFeatureExtractor."
            )

        return df


if __name__ == "__main__":
    windows = create_windows_for_subject("S1")

    extractor = FeatureExtractor()
    feature_vectors = extractor.extract_from_windows(windows)

    df = extractor.to_dataframe(feature_vectors)

    print("Total windows:", len(windows))
    print("Total feature vectors:", len(feature_vectors))
    print("DataFrame shape:", df.shape)

    print("\nColumns:")
    for col in df.columns:
        print(col)

    print("\nFirst rows:")
    print(df.head())

    print("\nTarget distribution:")
    print(df["target_class"].value_counts())

    output_dir = ROOT_DIR / "results" / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "S1_features.csv"
    df.to_csv(output_path, index=False)

    print(f"\nSaved features to: {output_path}")