"""
Run full 5-seed reproducible benchmark using validation-selected lookback and hyperparameters.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from metroflow.config import DEFAULT_DATASET_PATH, EXPERIMENTS_DIR, RANDOM_SEEDS
from metroflow.experiments import run_full_benchmark


def main() -> None:
    tuning_path = EXPERIMENTS_DIR / "tuning_results.json"
    lookback = 24
    selected_configs = None
    if tuning_path.exists():
        with open(tuning_path, "r", encoding="utf-8") as f:
            tuning = json.load(f)
        lookback = int(tuning["lookback_selection"]["best_lookback"])
        selected_configs = tuning["hyperparameter_search"]["selected_configs"]
        print(f"Loaded tuned lookback={lookback} and validation-selected configs.")

    summary = run_full_benchmark(
        dataset_path=DEFAULT_DATASET_PATH,
        lookback=lookback,
        selected_configs=selected_configs,
        seeds=RANDOM_SEEDS,
        epochs=22,
    )
    print("\n=== BENCHMARK COMPLETE ===")
    print("Best Overall Model:", summary["dynamic_selection"]["best_overall_model"]["display_name"])
    print("Best Primary Model:", summary["dynamic_selection"]["best_primary_model"]["display_name"])
    for row in summary["model_summary"]:
        print(
            f"{row['rank']:2d}. {row['display_name']:38s} | RMSE={row['rmse_mean']:7.2f}±{row['rmse_std']:5.2f} "
            f"| MAE={row['mae_mean']:6.2f} | WAPE={row['wape_mean']:5.2f}% | R2={row['r2_mean']:.4f}"
        )


if __name__ == "__main__":
    main()
