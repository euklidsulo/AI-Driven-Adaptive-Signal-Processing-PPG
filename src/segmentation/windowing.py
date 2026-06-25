import sys
from pathlib import Path
from typing import List

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT_DIR))

from src.dataset.loader import load_subject
from src.segmentation.window import SignalWindow


FS_PPG = 64
FS_ACC = 32
FS_HR = 2
FS_ACTIVITY = 4


def _slice_by_time(
    signal: np.ndarray,
    fs: int,
    start_time: float,
    end_time: float,
) -> np.ndarray:
    start_idx = int(start_time * fs)
    end_idx = int(end_time * fs)
    return signal[start_idx:end_idx]


def _minimum_signal_duration(
    ppg: np.ndarray,
    acc: np.ndarray,
    hr_reference: np.ndarray,
    activity: np.ndarray,
) -> float:
    ppg_duration = len(ppg) / FS_PPG
    acc_duration = len(acc) / FS_ACC
    hr_duration = len(hr_reference) / FS_HR
    activity_duration = len(activity) / FS_ACTIVITY

    return min(
        ppg_duration,
        acc_duration,
        hr_duration,
        activity_duration,
    )


def create_windows_for_subject(
    subject_id: str,
    data_dir: str = "data/ppg_dalia",
    window_length_seconds: float = 8.0,
    overlap: float = 0.5,
) -> List[SignalWindow]:
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in the interval [0, 1).")

    data = load_subject(subject_id, data_dir=data_dir)

    ppg = data["signal"]["wrist"]["BVP"].squeeze()
    acc = data["signal"]["wrist"]["ACC"]
    hr_reference = data["label"].squeeze()
    activity = data["activity"].squeeze()

    total_duration = _minimum_signal_duration(
        ppg=ppg,
        acc=acc,
        hr_reference=hr_reference,
        activity=activity,
    )

    step_seconds = window_length_seconds * (1 - overlap)

    expected_ppg_len = int(window_length_seconds * FS_PPG)
    expected_acc_len = int(window_length_seconds * FS_ACC)
    expected_hr_len = int(window_length_seconds * FS_HR)
    expected_activity_len = int(window_length_seconds * FS_ACTIVITY)

    windows: List[SignalWindow] = []

    start_time = 0.0
    window_id = 0

    while start_time + window_length_seconds <= total_duration:
        end_time = start_time + window_length_seconds

        ppg_segment = _slice_by_time(ppg, FS_PPG, start_time, end_time)
        acc_segment = _slice_by_time(acc, FS_ACC, start_time, end_time)
        hr_segment = _slice_by_time(hr_reference, FS_HR, start_time, end_time)
        activity_segment = _slice_by_time(activity, FS_ACTIVITY, start_time, end_time)

        if len(ppg_segment) != expected_ppg_len:
            break

        if len(acc_segment) != expected_acc_len:
            break

        if len(hr_segment) != expected_hr_len:
            break

        if len(activity_segment) != expected_activity_len:
            break

        start_sample_ppg = int(start_time * FS_PPG)
        end_sample_ppg = int(end_time * FS_PPG)

        window = SignalWindow(
            subject_id=subject_id,
            window_id=window_id,
            start_time=start_time,
            end_time=end_time,
            duration=window_length_seconds,
            start_sample_ppg=start_sample_ppg,
            end_sample_ppg=end_sample_ppg,
            ppg=ppg_segment,
            acc=acc_segment,
            hr_reference=hr_segment,
            activity=activity_segment,
            fs_ppg=FS_PPG,
            fs_acc=FS_ACC,
            fs_hr=FS_HR,
            fs_activity=FS_ACTIVITY,
        )

        if window.is_valid():
            windows.append(window)

        window_id += 1
        start_time += step_seconds

    return windows


def create_windows_for_all_subjects(
    subject_ids: List[str],
    data_dir: str = "data/ppg_dalia",
    window_length_seconds: float = 8.0,
    overlap: float = 0.5,
) -> List[SignalWindow]:
    all_windows: List[SignalWindow] = []

    for subject_id in subject_ids:
        subject_windows = create_windows_for_subject(
            subject_id=subject_id,
            data_dir=data_dir,
            window_length_seconds=window_length_seconds,
            overlap=overlap,
        )

        all_windows.extend(subject_windows)

    return all_windows


if __name__ == "__main__":
    windows = create_windows_for_subject("S1")

    print(f"Total windows: {len(windows)}")

    if windows:
        print("\nFirst window summary:")
        print(windows[0].summary())

        print("\nLast window summary:")
        print(windows[-1].summary())