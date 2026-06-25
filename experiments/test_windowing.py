import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from src.segmentation.windowing import create_windows_for_subject


def test_subject_windowing(subject_id: str):
    print("=" * 70)
    print(f"Testing subject: {subject_id}")

    windows = create_windows_for_subject(subject_id)

    print(f"Total windows: {len(windows)}")

    if not windows:
        print("No windows created.")
        return

    invalid_windows = [w for w in windows if not w.is_valid()]

    print(f"Invalid windows: {len(invalid_windows)}")

    first = windows[0]
    last = windows[-1]

    print("\nFirst window:")
    print(first.summary())

    print("\nLast window:")
    print(last.summary())

    ppg_shapes = {w.ppg.shape for w in windows}
    acc_shapes = {w.acc.shape for w in windows}
    hr_shapes = {w.hr_reference.shape for w in windows}
    activity_shapes = {w.activity.shape for w in windows}

    print("\nShape consistency:")
    print("PPG shapes:", ppg_shapes)
    print("ACC shapes:", acc_shapes)
    print("HR shapes:", hr_shapes)
    print("Activity shapes:", activity_shapes)

    dominant_activities = np.array([w.dominant_activity() for w in windows])
    unique_activities = np.unique(dominant_activities)

    print("\nDominant activity labels in windows:")
    print(unique_activities)

    mean_hr_values = np.array([w.mean_hr_reference() for w in windows])
    print("\nHR reference summary:")
    print(f"Min HR: {np.nanmin(mean_hr_values):.2f}")
    print(f"Max HR: {np.nanmax(mean_hr_values):.2f}")
    print(f"Mean HR: {np.nanmean(mean_hr_values):.2f}")
    print(f"Std HR: {np.nanstd(mean_hr_values):.2f}")


def main():
    subject_ids = ["S1", "S2", "S3"]

    for subject_id in subject_ids:
        test_subject_windowing(subject_id)


if __name__ == "__main__":
    main()