import numpy as np
from scipy.signal import find_peaks, periodogram

# -------------------------------------------------------
# Real-time label generation thresholds
# These constants define the rule-based classifier used to
# generate quality_class from signal features only.
# No hr_reference or hr_error is used.
# -------------------------------------------------------

# Good class thresholds
# Calibrated on PPG-DaLiA (8 s windows, 64 Hz) — expected ~20% of windows.
GOOD_SQI = 0.76
GOOD_SNR = 3.0
GOOD_SPECTRAL_QUALITY = 0.70
GOOD_PEAK_CONSISTENCY = 0.72
GOOD_MOTION_INDEX_MAX = 0.15
GOOD_JERK_INDEX_MAX = 3.5
GOOD_NUM_PEAKS_MIN = 7

# Moderate Noise class thresholds — expected ~48% of windows.
MODERATE_SQI = 0.62
MODERATE_SPECTRAL_QUALITY = 0.55
MODERATE_PEAK_CONSISTENCY = 0.65
MODERATE_MOTION_INDEX_MAX = 0.30

# High Noise class thresholds — expected ~24% of windows.
HIGH_NOISE_SQI = 0.56
HIGH_NOISE_SPECTRAL_QUALITY = 0.54

# Unusable: windows that fail High Noise thresholds (~7%).
# Additionally, flat-line signals (very low amplitude) are always Unusable.
MINIMUM_SIGNAL_AMPLITUDE = 5.0

# -------------------------------------------------------
# SQI component weights (must sum to 1.0)
# -------------------------------------------------------

SQI_WEIGHT_SNR = 0.25
SQI_WEIGHT_SPECTRAL = 0.20
SQI_WEIGHT_PEAK = 0.20
SQI_WEIGHT_AMPLITUDE = 0.15
SQI_WEIGHT_MOTION = 0.10
SQI_WEIGHT_JERK = 0.10

# -------------------------------------------------------
# SQI normalization parameters
# -------------------------------------------------------

SNR_NORM_OFFSET = 10.0
SNR_NORM_RANGE = 25.0
MOTION_NORM_MAX = 1.2
JERK_NORM_MAX = 8.0
AMPLITUDE_NORM_MAX = 300.0


class QualityFeatureExtractor:
    """
    Computes signal quality features from one PPG window and one
    accelerometer window.

    Output is used for:
    - Real-time-compatible label generation (quality_class)
    - Offline evaluation metrics (hr_error)
    - Decision Engine input (sqi, confidence_score)

    Important:
    quality_class is assigned using ONLY features available during
    real-time inference. hr_error is preserved as an offline metric
    but must NOT be used for quality_class assignment.
    """

    def __init__(self, fs_ppg: int = 64, fs_acc: int = 32):
        self.fs_ppg = fs_ppg
        self.fs_acc = fs_acc

    def extract(
        self,
        ppg: np.ndarray,
        acc: np.ndarray,
        estimated_hr: float = np.nan,
        hr_reference: float = np.nan,
    ) -> dict:
        features = {}

        ppg = np.asarray(ppg).flatten()
        acc = np.asarray(acc)

        if ppg.size == 0:
            raise ValueError("PPG segment is empty.")

        if acc.ndim != 2 or acc.shape[1] != 3:
            raise ValueError(f"ACC segment must have shape (N, 3). Got: {acc.shape}")

        # -------------------------------------------------
        # Basic PPG signal properties
        # -------------------------------------------------

        signal_amplitude = float(np.max(ppg) - np.min(ppg))

        features["signal_mean"] = float(np.mean(ppg))
        features["signal_std"] = float(np.std(ppg))
        features["signal_amplitude"] = signal_amplitude
        features["signal_energy"] = float(np.sum(ppg ** 2))

        # -------------------------------------------------
        # Motion features from accelerometer
        # -------------------------------------------------

        magnitude = np.sqrt(np.sum(acc ** 2, axis=1))
        motion_index = float(np.std(magnitude))
        features["motion_index"] = motion_index

        # -------------------------------------------------
        # Jerk Index
        # -------------------------------------------------

        jerk = np.diff(magnitude) * self.fs_acc
        jerk_index = float(np.sqrt(np.mean(jerk ** 2))) if len(jerk) > 0 else 0.0
        features["jerk_index"] = jerk_index

        # -------------------------------------------------
        # Peak consistency
        # -------------------------------------------------

        peaks, _ = find_peaks(ppg, distance=int(self.fs_ppg * 0.4))
        num_peaks = len(peaks)

        if num_peaks > 2:
            ibi = np.diff(peaks) / self.fs_ppg
            ibi_mean = np.mean(ibi)
            ibi_std = np.std(ibi)
            peak_consistency = float(1.0 - np.clip(ibi_std / ibi_mean, 0, 1)) if ibi_mean > 0 else 0.0
        else:
            peak_consistency = 0.0

        features["peak_consistency"] = float(peak_consistency)
        features["num_peaks_quality"] = int(num_peaks)

        # -------------------------------------------------
        # Frequency-domain quality
        # -------------------------------------------------

        freq, power = periodogram(ppg, fs=self.fs_ppg)

        hr_band = (freq >= 0.7) & (freq <= 3.0)
        total_power = np.sum(power) + 1e-12
        hr_band_power = np.sum(power[hr_band])

        spectral_quality = float(np.clip(hr_band_power / total_power, 0, 1))
        features["spectral_quality"] = spectral_quality

        # -------------------------------------------------
        # SNR approximation
        # -------------------------------------------------

        noise_power = total_power - hr_band_power + 1e-12
        snr = float(10 * np.log10((hr_band_power + 1e-12) / noise_power))
        features["snr"] = snr

        # -------------------------------------------------
        # HR Error — offline evaluation metric only.
        # NOT used for quality_class assignment.
        # Preserved to allow post-hoc validation of label quality.
        # -------------------------------------------------

        if np.isnan(estimated_hr) or np.isnan(hr_reference):
            hr_error = np.nan
        else:
            hr_error = float(abs(estimated_hr - hr_reference))
        features["hr_error"] = hr_error

        # -------------------------------------------------
        # Normalized components for SQI
        # -------------------------------------------------

        snr_norm = float(np.clip((snr + SNR_NORM_OFFSET) / SNR_NORM_RANGE, 0, 1))
        motion_norm = float(np.clip(motion_index / MOTION_NORM_MAX, 0, 1))
        jerk_norm = float(np.clip(jerk_index / JERK_NORM_MAX, 0, 1))
        amplitude_norm = float(np.clip(signal_amplitude / AMPLITUDE_NORM_MAX, 0, 1))
        peak_norm = float(np.clip(peak_consistency, 0, 1))
        spectral_norm = float(np.clip(spectral_quality, 0, 1))

        # -------------------------------------------------
        # Signal Quality Index
        # -------------------------------------------------

        sqi = float(np.clip(
            SQI_WEIGHT_SNR * snr_norm
            + SQI_WEIGHT_SPECTRAL * spectral_norm
            + SQI_WEIGHT_PEAK * peak_norm
            + SQI_WEIGHT_AMPLITUDE * amplitude_norm
            + SQI_WEIGHT_MOTION * (1 - motion_norm)
            + SQI_WEIGHT_JERK * (1 - jerk_norm),
            0, 1,
        ))
        features["sqi"] = sqi

        # -------------------------------------------------
        # Confidence Score
        # -------------------------------------------------

        confidence_score = float(np.clip(
            0.65 * sqi + 0.20 * (1 - motion_norm) + 0.15 * peak_norm,
            0, 1,
        ))
        features["confidence_score"] = confidence_score

        # -------------------------------------------------
        # Label Generation Protocol
        # Uses ONLY features computable from the raw PPG/ACC window.
        # hr_reference is intentionally excluded from this decision.
        # -------------------------------------------------

        features["quality_class"] = self._class_from_realtime_features(
            sqi=sqi,
            snr=snr,
            spectral_quality=spectral_quality,
            peak_consistency=peak_consistency,
            motion_index=motion_index,
            jerk_index=jerk_index,
            signal_amplitude=signal_amplitude,
            num_peaks=num_peaks,
        )

        return features

    def _class_from_realtime_features(
        self,
        sqi: float,
        snr: float,
        spectral_quality: float,
        peak_consistency: float,
        motion_index: float,
        jerk_index: float,
        signal_amplitude: float,
        num_peaks: int,
    ) -> str:
        """
        Assigns quality_class using only features available during real-time
        inference. No hr_reference or hr_error is used.

        The hierarchical rule set evaluates from best to worst class.
        A window must satisfy ALL conditions for a class to be assigned.
        """
        if (
            sqi >= GOOD_SQI
            and snr >= GOOD_SNR
            and spectral_quality >= GOOD_SPECTRAL_QUALITY
            and peak_consistency >= GOOD_PEAK_CONSISTENCY
            and motion_index < GOOD_MOTION_INDEX_MAX
            and jerk_index < GOOD_JERK_INDEX_MAX
            and num_peaks >= GOOD_NUM_PEAKS_MIN
        ):
            return "Good"

        if (
            sqi >= MODERATE_SQI
            and spectral_quality >= MODERATE_SPECTRAL_QUALITY
            and peak_consistency >= MODERATE_PEAK_CONSISTENCY
            and motion_index < MODERATE_MOTION_INDEX_MAX
        ):
            return "Moderate Noise"

        if signal_amplitude < MINIMUM_SIGNAL_AMPLITUDE:
            return "Unusable"

        if (
            sqi >= HIGH_NOISE_SQI
            and spectral_quality >= HIGH_NOISE_SPECTRAL_QUALITY
        ):
            return "High Noise"

        return "Unusable"
