import pickle
from pathlib import Path


def load_subject(subject_id: str, data_dir: str = "data/ppg_dalia"):
    subject_path = Path(data_dir) / subject_id / f"{subject_id}.pkl"

    if not subject_path.exists():
        raise FileNotFoundError(f"Subject file not found: {subject_path}")

    with open(subject_path, "rb") as f:
        data = pickle.load(f, encoding="latin1")

    return data


if __name__ == "__main__":
    data = load_subject("S1")

    print("\nTop-level keys:")
    print(data.keys())

    print("\nSignal keys:")
    print(data["signal"].keys())

    print("\nWrist keys:")
    print(data["signal"]["wrist"].keys())

    print("\nChest keys:")
    print(data["signal"]["chest"].keys())

    print("\nShapes:")
    print("PPG:", data["signal"]["wrist"]["BVP"].shape)
    print("ACC wrist:", data["signal"]["wrist"]["ACC"].shape)
    print("Label / HR reference:", data["label"].shape)
    print("Activity:", data["activity"].shape)
    print("R-peaks:", data["rpeaks"].shape)