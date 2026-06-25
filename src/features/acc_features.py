import numpy as np


class ACCFeatureExtractor:
    """
    Extracts numerical motion features from one wrist accelerometer window.
    Input shape expected: (N, 3), columns = ACC X, ACC Y, ACC Z.
    """

    def __init__(self, fs: int = 32):
        self.fs = fs

    def extract(self, acc: np.ndarray) -> dict:
        features = {}

        acc = np.asarray(acc)

        if acc.ndim != 2 or acc.shape[1] != 3:
            raise ValueError(
                f"ACC segment must have shape (N, 3). Got: {acc.shape}"
            )

        acc_x = acc[:, 0]
        acc_y = acc[:, 1]
        acc_z = acc[:, 2]

        magnitude = np.sqrt(acc_x**2 + acc_y**2 + acc_z**2)

        jerk = np.diff(magnitude) * self.fs

        axes = {
            "x": acc_x,
            "y": acc_y,
            "z": acc_z,
        }

        for axis_name, axis_data in axes.items():
            features[f"{axis_name}_mean"] = float(np.mean(axis_data))
            features[f"{axis_name}_std"] = float(np.std(axis_data))
            features[f"{axis_name}_var"] = float(np.var(axis_data))
            features[f"{axis_name}_min"] = float(np.min(axis_data))
            features[f"{axis_name}_max"] = float(np.max(axis_data))
            features[f"{axis_name}_range"] = float(
                np.max(axis_data) - np.min(axis_data)
            )
            features[f"{axis_name}_rms"] = float(
                np.sqrt(np.mean(axis_data**2))
            )
            features[f"{axis_name}_energy"] = float(
                np.sum(axis_data**2)
            )

        features["magnitude_mean"] = float(np.mean(magnitude))
        features["magnitude_std"] = float(np.std(magnitude))
        features["magnitude_var"] = float(np.var(magnitude))
        features["magnitude_min"] = float(np.min(magnitude))
        features["magnitude_max"] = float(np.max(magnitude))
        features["magnitude_range"] = float(
            np.max(magnitude) - np.min(magnitude)
        )
        features["magnitude_rms"] = float(
            np.sqrt(np.mean(magnitude**2))
        )
        features["magnitude_energy"] = float(
            np.sum(magnitude**2)
        )

        features["motion_index"] = float(np.std(magnitude))

        if len(jerk) > 0:
            features["jerk_mean"] = float(np.mean(jerk))
            features["jerk_std"] = float(np.std(jerk))
            features["jerk_var"] = float(np.var(jerk))
            features["jerk_rms"] = float(
                np.sqrt(np.mean(jerk**2))
            )
            features["jerk_energy"] = float(
                np.sum(jerk**2)
            )
        else:
            features["jerk_mean"] = np.nan
            features["jerk_std"] = np.nan
            features["jerk_var"] = np.nan
            features["jerk_rms"] = np.nan
            features["jerk_energy"] = np.nan

        return features