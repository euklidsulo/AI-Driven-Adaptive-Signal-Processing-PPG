import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT_DIR))

from src.dataset.loader import load_subject


FS_PPG = 64
FS_ACC = 32
FS_HR = 2
FS_ACTIVITY = 4


def _slice_signal(signal: np.ndarray, fs: int, start_second: int, duration: int):
    start_idx = int(start_second * fs)
    end_idx = int((start_second + duration) * fs)
    return signal[start_idx:end_idx]


def _time_axis(length: int, fs: int, start_second: int):
    return start_second + np.arange(length) / fs


def plot_subject_signals(
    subject_id: str = "S1",
    start_second: int = 0,
    duration: int = 60,
    data_dir: str = "data/ppg_dalia",
    save: bool = True,
):
    data = load_subject(subject_id, data_dir=data_dir)

    ppg = data["signal"]["wrist"]["BVP"].squeeze()
    acc = data["signal"]["wrist"]["ACC"]
    hr_ref = data["label"].squeeze()
    activity = data["activity"].squeeze()

    ppg_seg = _slice_signal(ppg, FS_PPG, start_second, duration)
    acc_seg = _slice_signal(acc, FS_ACC, start_second, duration)
    hr_seg = _slice_signal(hr_ref, FS_HR, start_second, duration)
    activity_seg = _slice_signal(activity, FS_ACTIVITY, start_second, duration)

    t_ppg = _time_axis(len(ppg_seg), FS_PPG, start_second)
    t_acc = _time_axis(len(acc_seg), FS_ACC, start_second)
    t_hr = _time_axis(len(hr_seg), FS_HR, start_second)
    t_activity = _time_axis(len(activity_seg), FS_ACTIVITY, start_second)

    print(f"\nSubject: {subject_id}")
    print(f"Time range: {start_second}s – {start_second + duration}s")
    print("PPG segment shape:", ppg_seg.shape)
    print("ACC segment shape:", acc_seg.shape)
    print("HR segment shape:", hr_seg.shape)
    print("Activity segment shape:", activity_seg.shape)
    print("Unique activity labels in full signal:", np.unique(activity))
    print("Unique activity labels in selected window:", np.unique(activity_seg))

    fig, axes = plt.subplots(4, 1, figsize=(15, 10), sharex=True)

    axes[0].plot(t_ppg, ppg_seg)
    axes[0].set_title(f"{subject_id} - Wrist PPG / BVP Signal")
    axes[0].set_ylabel("BVP")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t_acc, acc_seg[:, 0], label="ACC X")
    axes[1].plot(t_acc, acc_seg[:, 1], label="ACC Y")
    axes[1].plot(t_acc, acc_seg[:, 2], label="ACC Z")
    axes[1].set_title("Wrist Accelerometer")
    axes[1].set_ylabel("ACC")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t_hr, hr_seg, "-o", markersize=3)
    axes[2].set_title("Heart Rate Reference")
    axes[2].set_ylabel("HR bpm")
    axes[2].grid(True, alpha=0.3)

    axes[3].step(t_activity, activity_seg, where="post")
    axes[3].set_title("Activity Labels")
    axes[3].set_ylabel("Activity")
    axes[3].set_xlabel("Time (seconds)")
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()

    if save:
        output_dir = ROOT_DIR / "results" / "figures"
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = (
            output_dir
            / f"{subject_id}_signals_{start_second}s_{duration}s.png"
        )

        plt.savefig(output_path, dpi=300)
        print(f"Saved figure to: {output_path}")

    plt.show()


if __name__ == "__main__":
    plot_subject_signals(
        subject_id="S1",
        start_second=0,
        duration=60,
        save=True,
    )

    