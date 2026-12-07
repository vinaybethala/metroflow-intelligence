"""
Run systematic feature & fusion ablation study (Experiments A-E) for GRU and LSTM.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from metroflow.ablation import run_ablation_study
from metroflow.config import DEFAULT_DATASET_PATH, EXPERIMENTS_DIR, RANDOM_SEEDS


def main() -> None:
    tuning_path = EXPERIMENTS_DIR / "tuning_results.json"
    lookback = 24
    gru_cfg = None
    lstm_cfg = None
    if tuning_path.exists():
        with open(tuning_path, "r", encoding="utf-8") as f:
            tuning = json.load(f)
        lookback = int(tuning["lookback_selection"]["best_lookback"])
        selected = tuning["hyperparameter_search"]["selected_configs"]
        gru_cfg = selected.get("affn_gru")
        lstm_cfg = selected.get("affn_lstm")

    res = run_ablation_study(
        dataset_path=DEFAULT_DATASET_PATH,
        lookback=lookback,
        gru_cfg=gru_cfg,
        lstm_cfg=lstm_cfg,
        seeds=(42, 123),
        epochs=18,
    )
    print("\n=== ABLATION STUDY COMPLETE ===")
    for row in res["ablation_summary"]:
        print(
            f"[{row['rnn_type']}] {row['experiment_code']} ({row['configuration']:38s}) | "
            f"RMSE={row['rmse_mean']:7.2f}±{row['rmse_std']:5.2f} | Gain vs Exp A={row['rel_gain_vs_exp_a_pct']:+5.2f}%"
        )


if __name__ == "__main__":
    main()
