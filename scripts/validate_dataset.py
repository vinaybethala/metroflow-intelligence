"""
Run dataset validation and generate reports/dataset_validation.{json,md} and reports/dataset_summary.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from metroflow.config import DEFAULT_DATASET_PATH, REPORTS_DIR, ensure_directories
from metroflow.data import (
    compute_chronological_split_boundaries,
    prepare_canonical_hourly_dataframe,
    save_dataset_validation_report,
    validate_dataset,
)
from metroflow.sequences import prepare_aligned_datasets


def main() -> None:
    ensure_directories()
    report = validate_dataset(DEFAULT_DATASET_PATH)
    canonical = prepare_canonical_hourly_dataframe(DEFAULT_DATASET_PATH)
    boundaries = compute_chronological_split_boundaries(canonical)
    prepared = prepare_aligned_datasets(canonical, boundaries, lookback=24)

    summary = {
        "dataset": report,
        "chronological_split_boundaries": {
            k: str(v) for k, v in boundaries.items() if not k.endswith("_ts")
        },
        "aligned_window_counts": {
            "lookback_hours": 24,
            "train_samples": int(len(prepared.y_raw["train"])),
            "val_samples": int(len(prepared.y_raw["val"])),
            "test_samples": int(len(prepared.y_raw["test"])),
            "seq_feature_dim": int(prepared.X_seq["train"].shape[-1]),
            "cal_feature_dim": int(prepared.X_cal["train"].shape[-1]),
            "weather_feature_dim": int(prepared.X_weather["train"].shape[-1]),
            "tab_feature_dim": int(prepared.X_tab["train"].shape[-1]),
        },
    }

    save_dataset_validation_report(
        report,
        REPORTS_DIR / "dataset_validation.json",
        REPORTS_DIR / "dataset_validation.md",
    )
    with open(REPORTS_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Validation complete.")
    print(json.dumps(summary["aligned_window_counts"], indent=2))


if __name__ == "__main__":
    main()
