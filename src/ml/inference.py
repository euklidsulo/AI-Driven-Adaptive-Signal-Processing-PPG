"""
Real-time inference for PPG signal quality classification.

Accepts a single PPG/ACC window, extracts features using the same
extractors used during training, aligns features with the saved model
bundle, predicts quality class, and returns a decision from the
DecisionEngine.
"""

import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from src.features.acc_features import ACCFeatureExtractor
from src.features.ppg_features import PPGFeatureExtractor
from src.filters.filter_pipeline import apply_filter_by_decision
from src.ml.decision_engine import make_decision
from src.ml.ml_utils import load_model_bundle

DEFAULT_MODEL_PATH = ROOT / "results" / "models" / "random_forest.pkl"


class PPGInferencePipeline:
    """
    End-to-end inference pipeline for one PPG/ACC window.

    Loads the model bundle once at construction time. Call predict()
    for each new window — feature extraction is performed inline.
    """

    def __init__(self, model_path: Optional[Path] = None):
        path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        bundle = load_model_bundle(path)

        self.model = bundle["model"]
        self.feature_names = bundle["feature_names"]
        self.class_names = bundle["class_names"]

        self._ppg_extractor = PPGFeatureExtractor(fs=64)
        self._acc_extractor = ACCFeatureExtractor(fs=32)

    def predict(
        self,
        ppg: np.ndarray,
        acc: np.ndarray,
        confidence_score: Optional[float] = None,
        apply_filter: bool = False,
    ) -> Dict:
        """
        Predict quality class for one window and optionally apply the filter.

        Args:
            ppg:              1-D PPG signal array (64 Hz, 8 s → 512 samples).
            acc:              2-D accelerometer array of shape (N, 3) at 32 Hz.
            confidence_score: Precomputed SQI confidence score (optional).
                              Pass this from QualityFeatureExtractor if available.
            apply_filter:     If True, run the filter pipeline and include
                              a "filter_result" key in the returned dict.
                              Default False preserves backward compatibility.

        Returns:
            dict with keys: predicted_class, probabilities, decision.
            When apply_filter=True, also includes: filter_result.
        """
        ppg = np.asarray(ppg).flatten()
        acc = np.asarray(acc)

        if ppg.size == 0:
            raise ValueError("PPG array is empty.")
        if acc.ndim != 2 or acc.shape[1] != 3:
            raise ValueError(f"ACC must have shape (N, 3). Got: {acc.shape}")

        # Extract the same feature groups used during training
        ppg_features = self._ppg_extractor.extract(ppg)
        acc_features = self._acc_extractor.extract(acc)

        # Build a flat row with the same column naming convention used by FeatureVector
        row = {}
        for key, value in ppg_features.items():
            row[f"ppg_{key}"] = value
        for key, value in acc_features.items():
            row[f"acc_{key}"] = value

        X = pd.DataFrame([row])

        # Keep only the features the model was trained on, in the same order.
        # Missing columns are filled with NaN so that the model can still run
        # (RandomForest handles NaN by averaging over available splits).
        missing_cols = [f for f in self.feature_names if f not in X.columns]
        if missing_cols:
            X = pd.concat(
                [X, pd.DataFrame({c: [float("nan")] for c in missing_cols})],
                axis=1,
            )

        X = X[self.feature_names]

        proba = self.model.predict_proba(X)[0]
        predicted_id = int(self.model.predict(X)[0])
        predicted_class = self.class_names[predicted_id]

        probabilities = {
            name: round(float(p), 4)
            for name, p in zip(self.class_names, proba)
        }

        decision = make_decision(
            predicted_class=predicted_class,
            probabilities=probabilities,
            confidence=confidence_score,
        )

        result: Dict = {
            "predicted_class": predicted_class,
            "probabilities": probabilities,
            "decision": decision,
        }

        if apply_filter:
            result["filter_result"] = apply_filter_by_decision(
                ppg=ppg,
                decision=decision,
                acc=acc,
                fs=64,
            )

        return result


def predict_window(
    ppg: np.ndarray,
    acc: np.ndarray,
    model_path: Optional[Path] = None,
    confidence_score: Optional[float] = None,
    apply_filter: bool = False,
) -> Dict:
    """
    Module-level convenience function for single-window prediction.

    Creates a new pipeline instance on each call — use PPGInferencePipeline
    directly when processing many windows to avoid repeated model loading.
    """
    pipeline = PPGInferencePipeline(model_path=model_path)
    return pipeline.predict(
        ppg=ppg,
        acc=acc,
        confidence_score=confidence_score,
        apply_filter=apply_filter,
    )


if __name__ == "__main__":
    print("Inference self-test with synthetic data...")

    rng = np.random.default_rng(0)
    dummy_ppg = rng.standard_normal(512).astype(np.float32)
    dummy_acc = rng.standard_normal((256, 3)).astype(np.float32)

    result = predict_window(dummy_ppg, dummy_acc)

    print(f"Predicted class : {result['predicted_class']}")
    print(f"Probabilities   : {result['probabilities']}")
    print(f"Action          : {result['decision']['action']}")
    print(f"Filter          : {result['decision']['filter']}")
    print(f"Accept window   : {result['decision']['accept_window']}")
    print(f"Reason          : {result['decision']['reason']}")
