import numpy as np
from scipy.signal import find_peaks
from scipy.signal import periodogram
from scipy.stats import kurtosis
from scipy.stats import skew


class PPGFeatureExtractor:
    """
    Extracts numerical features from one PPG window.
    """

    def __init__(self, fs: int = 64):
        self.fs = fs

    def extract(self, ppg: np.ndarray) -> dict:

        features = {}

        ppg = np.asarray(ppg).flatten()

        # -------------------------------------------------
        # Time-domain features
        # -------------------------------------------------

        features["mean"] = float(np.mean(ppg))

        features["std"] = float(np.std(ppg))

        features["variance"] = float(np.var(ppg))

        features["min"] = float(np.min(ppg))

        features["max"] = float(np.max(ppg))

        features["range"] = float(np.max(ppg) - np.min(ppg))

        features["rms"] = float(np.sqrt(np.mean(ppg ** 2)))

        features["energy"] = float(np.sum(ppg ** 2))

        features["skewness"] = float(skew(ppg))

        features["kurtosis"] = float(kurtosis(ppg))

        # -------------------------------------------------
        # Peak features
        # -------------------------------------------------

        peaks, _ = find_peaks(
            ppg,
            distance=int(self.fs * 0.4)
        )

        features["num_peaks"] = len(peaks)

        if len(peaks) > 1:

            ibi = np.diff(peaks) / self.fs

            features["ibi_mean"] = float(np.mean(ibi))

            features["ibi_std"] = float(np.std(ibi))

            features["peak_rate"] = float(len(peaks) / (len(ppg) / self.fs))

            features["estimated_hr"] = float(
                60.0 / np.mean(ibi)
            )

        else:

            features["ibi_mean"] = np.nan

            features["ibi_std"] = np.nan

            features["peak_rate"] = np.nan

            features["estimated_hr"] = np.nan

        # -------------------------------------------------
        # Frequency-domain features
        # -------------------------------------------------

        freq, power = periodogram(
            ppg,
            fs=self.fs
        )

        dominant_index = np.argmax(power)

        features["dominant_frequency"] = float(
            freq[dominant_index]
        )

        features["dominant_power"] = float(
            power[dominant_index]
        )

        power_norm = power / (np.sum(power) + 1e-12)

        spectral_entropy = -np.sum(
            power_norm * np.log2(power_norm + 1e-12)
        )

        features["spectral_entropy"] = float(
            spectral_entropy
        )

        return features