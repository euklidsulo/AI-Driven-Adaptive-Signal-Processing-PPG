"""
Run all experiments (01–07) in order and save a summary report.

Usage:
    python experiments/run_all_experiments.py

Outputs:
    results/metrics/all_experiments_summary.json
"""

import importlib
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from experiment_utils import METRICS_DIR, ensure_output_dirs, save_json

EXPERIMENTS = [
    ("experiment_01_ai_filter_selection",
     "AI Filter Selection Demo (Subject S3)"),
    ("experiment_02_filter_comparison",
     "Fixed Filters vs AI Adaptive Filter (S3, S6, S8)"),
    ("experiment_03_model_classification_report",
     "Confusion Matrix and Classification Report"),
    ("experiment_04_roc_pr_curves",
     "ROC and Precision-Recall Curves"),
    ("experiment_05_feature_explainability",
     "Feature Importance and Explainability"),
    ("experiment_06_decision_timeline",
     "Decision Timeline for Subject S3"),
    ("experiment_07_digital_twin_snapshot",
     "Digital Twin Dashboard Snapshot"),
]

REQUIRED_OUTPUTS = [
    "results/figures/experiment_01_ai_filter_selection.png",
    "results/figures/experiment_02_sqi_improvement.png",
    "results/figures/experiment_03_confusion_matrix.png",
    "results/figures/experiment_04_roc_curves.png",
    "results/figures/experiment_05_top20_feature_importance.png",
    "results/figures/experiment_06_quality_timeline.png",
    "results/figures/experiment_07_digital_twin_snapshot.png",
    "results/metrics/all_experiments_summary.json",
]


def _run_experiment(module_name: str) -> dict:
    mod = importlib.import_module(module_name)
    return mod.run()


def main() -> None:
    ensure_output_dirs()
    overall_start = time.time()

    print("=" * 65)
    print("  PPG-DaLiA Thesis Experiments — Running all 7 experiments")
    print("=" * 65)

    summary_records = []

    for module_name, description in EXPERIMENTS:
        exp_num = module_name.split("_")[1]
        print(f"\n{'─' * 65}")
        print(f"  Experiment {exp_num}: {description}")
        print(f"{'─' * 65}")

        t0 = time.time()
        record = {
            "experiment_name": module_name,
            "description": description,
            "status": "pending",
            "runtime_seconds": None,
            "output_files": [],
            "error_message": None,
        }

        try:
            result = _run_experiment(module_name)
            record["status"] = result.get("status", "success")
            record["runtime_seconds"] = result.get("runtime_seconds",
                                                    round(time.time() - t0, 2))
            record["output_files"] = result.get("outputs", [])
            print(f"  ✓ Experiment {exp_num} completed in {record['runtime_seconds']:.1f}s")

        except Exception as e:
            record["status"] = "failed"
            record["runtime_seconds"] = round(time.time() - t0, 2)
            record["error_message"] = str(e)
            tb = traceback.format_exc()
            print(f"  ✗ Experiment {exp_num} FAILED: {e}")
            print(tb)

        summary_records.append(record)

    # ── Check required outputs ─────────────────────────────────────────
    print(f"\n{'─' * 65}")
    print("  Verifying required output files…")
    missing_outputs = []
    for rel_path in REQUIRED_OUTPUTS:
        full_path = ROOT / rel_path
        exists = full_path.exists()
        status = "OK  " if exists else "MISS"
        print(f"  [{status}] {rel_path}")
        if not exists:
            missing_outputs.append(rel_path)

    overall_runtime = round(time.time() - overall_start, 2)
    n_success = sum(1 for r in summary_records if r["status"] == "success")
    n_failed  = sum(1 for r in summary_records if r["status"] == "failed")

    print(f"\n{'=' * 65}")
    print(f"  Results: {n_success}/{len(EXPERIMENTS)} experiments succeeded")
    if n_failed:
        print(f"  WARNING: {n_failed} experiment(s) failed — see error_message in JSON")
    if missing_outputs:
        print(f"  WARNING: {len(missing_outputs)} required output(s) missing")
    print(f"  Total runtime: {overall_runtime:.1f}s")
    print(f"{'=' * 65}\n")

    summary_path = METRICS_DIR / "all_experiments_summary.json"
    save_json({
        "run_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_experiments": len(EXPERIMENTS),
        "n_success": n_success,
        "n_failed": n_failed,
        "total_runtime_seconds": overall_runtime,
        "missing_required_outputs": missing_outputs,
        "experiments": summary_records,
    }, summary_path)

    print(f"  Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
