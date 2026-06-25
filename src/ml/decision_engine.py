"""
Decision Engine for PPG signal quality classification.

Maps a predicted quality class to a concrete action:
- which filter to apply (or none)
- whether to accept or reject the window
- a human-readable reason

This module is used by inference.py and the downstream filter pipeline.
"""

from typing import Dict, Optional


# -------------------------------------------------------
# Decision map
# Defines the action policy for each quality class.
# -------------------------------------------------------

DECISION_MAP: Dict[str, Dict] = {
    "Good": {
        "action": "accept",
        "filter": "no_filter",
        "accept_window": True,
        "reason": "Signal quality is good. No filtering required.",
    },
    "Moderate Noise": {
        "action": "accept",
        "filter": "butterworth_bandpass",
        "accept_window": True,
        "reason": "Moderate noise detected. Applying bandpass filter.",
    },
    "High Noise": {
        "action": "accept_with_warning",
        "filter": "adaptive_lms",
        "accept_window": True,
        "reason": "High noise detected. Applying adaptive LMS filter; results may be degraded.",
    },
    "Unusable": {
        "action": "reject",
        "filter": "discard_window",
        "accept_window": False,
        "reason": "Signal quality is too poor to process. Window discarded.",
    },
}

# Confidence threshold below which a warning is added even for accepted windows
LOW_CONFIDENCE_THRESHOLD = 0.40


class DecisionEngine:
    """
    Maps a predicted quality class to a filtering action.

    Usage:
        engine = DecisionEngine()
        result = engine.decide("High Noise", confidence=0.61)
    """

    def decide(
        self,
        predicted_class: str,
        probabilities: Optional[Dict[str, float]] = None,
        confidence: Optional[float] = None,
    ) -> Dict:
        """
        Return a decision dictionary for the given predicted quality class.

        Args:
            predicted_class: One of "Good", "Moderate Noise", "High Noise", "Unusable".
            probabilities:   Per-class prediction probabilities (optional).
            confidence:      Overall confidence score from SQI (optional).

        Returns:
            dict with keys: quality_class, action, filter, accept_window, reason,
                            probabilities (if provided), confidence (if provided).
        """
        if predicted_class not in DECISION_MAP:
            raise ValueError(
                f"Unknown predicted_class '{predicted_class}'. "
                f"Expected one of: {sorted(DECISION_MAP.keys())}"
            )

        decision = dict(DECISION_MAP[predicted_class])
        decision["quality_class"] = predicted_class

        if probabilities is not None:
            decision["probabilities"] = probabilities

        if confidence is not None:
            decision["confidence"] = float(confidence)
            if confidence < LOW_CONFIDENCE_THRESHOLD and decision["accept_window"]:
                decision["reason"] += (
                    f" Low confidence ({confidence:.2f}): consider additional validation."
                )

        return decision


def make_decision(
    predicted_class: str,
    probabilities: Optional[Dict[str, float]] = None,
    confidence: Optional[float] = None,
) -> Dict:
    """Module-level convenience wrapper around DecisionEngine.decide()."""
    return DecisionEngine().decide(
        predicted_class=predicted_class,
        probabilities=probabilities,
        confidence=confidence,
    )
