"""
Run validation-only lookback selection and bounded hyperparameter tuning.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from metroflow.config import DEFAULT_DATASET_PATH, EXPERIMENTS_DIR, ensure_directories
from metroflow.data import compute_chronological_split_boundaries, prepare_canonical_hourly_dataframe
from metroflow.sequences import prepare_aligned_datasets
from metroflow.tuning import run_hyperparameter_search, save_tuning_results, select_best_lookback


def main() -> None:
    ensure_directories()
    canonical = prepare_canonical_hourly_dataframe(DEFAULT_DATASET_PATH)
    boundaries = compute_chronological_split_boundaries(canonical)

    print("Step 1: Lookback selection across {6, 12, 24, 48} on Validation split...", flush=True)
    lookback_res = select_best_lookback(canonical, boundaries, seed=42, epochs=16)
    best_l = lookback_res["best_lookback"]
    print("Lookback mean Val RMSE:", lookback_res["mean_val_rmse_by_lookback"], flush=True)
    print("Selected Lookback:", best_l, flush=True)

    print(f"Step 2: Hyperparameter search (lookback={best_l}) on Validation split...", flush=True)
    prep = prepare_aligned_datasets(canonical, boundaries, lookback=best_l)
    hp_res = run_hyperparameter_search(prep, seed=42, epochs=22)
    save_tuning_results(lookback_res, hp_res, EXPERIMENTS_DIR)

    print("Selected configurations:")
    print(json.dumps(hp_res["selected_configs"], indent=2))


if __name__ == "__main__":
    main()
