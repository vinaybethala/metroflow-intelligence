"""
Tests for Keras .keras model serialization, artifact consistency, dynamic best-model selection,
and cache invalidation.
"""
import json
import sys
from pathlib import Path

import keras
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from metroflow.artifacts import is_cache_valid, load_experiment_bundle
from metroflow.config import DEFAULT_DATASET_PATH, EXPERIMENTS_DIR, MODELS_DIR
from metroflow.metrics import compute_regression_metrics
from metroflow.models import build_affn_model, build_mlp_model


def test_affn_keras_build_save_reload(tmp_path):
    model = build_affn_model(lookback=12, seq_dim=10, cal_dim=8, weather_dim=6, rnn_type="gru", units=16, fusion_dim=16)
    x_seq = np.random.randn(4, 12, 10).astype(np.float32)
    x_cal = np.random.randn(4, 8).astype(np.float32)
    x_wea = np.random.randn(4, 6).astype(np.float32)

    out_before = model.predict([x_seq, x_cal, x_wea], verbose=0)
    save_path = tmp_path / "affn_test.keras"
    model.save(save_path)
    loaded = keras.models.load_model(save_path)
    out_after = loaded.predict([x_seq, x_cal, x_wea], verbose=0)
    keras.backend.clear_session()
    assert np.allclose(out_before, out_after, atol=1e-6)


def test_cache_invalidation_detects_dataset_change(tmp_path):
    bundle = load_experiment_bundle(DEFAULT_DATASET_PATH)
    # Create a modified dummy CSV file and verify cache validator rejects it
    fake_csv = tmp_path / "modified.csv"
    fake_csv.write_text("date_time,passenger_flow\n2020-01-01 00:00:00,100\n", encoding="utf-8")
    if (EXPERIMENTS_DIR / "experiment_metadata.json").exists():
        status = is_cache_valid(fake_csv)
        assert status["valid"] is False
        assert "changed" in status["reason"].lower()


def test_saved_experiment_artifacts_and_dynamic_winner_consistency():
    res_path = EXPERIMENTS_DIR / "research_results.json"
    pred_path = EXPERIMENTS_DIR / "predictions.csv"
    if not res_path.exists():
        return  # Skip post-experiment check before benchmark runs

    with open(res_path, "r", encoding="utf-8") as f:
        res = json.load(f)

    summary = res["model_summary"]
    dyn = res["dynamic_selection"]
    df_sum = pd.DataFrame(summary)

    # Best overall model must equal argmin(rmse_mean)
    min_row = df_sum.sort_values("rmse_mean", ascending=True).iloc[0]
    assert dyn["best_overall_model"]["model_key"] == min_row["model_key"]

    # Best primary model must equal argmin(rmse_mean) among primary models
    prim_min = df_sum[df_sum["is_primary"]].sort_values("rmse_mean", ascending=True).iloc[0]
    assert dyn["best_primary_model"]["model_key"] == prim_min["model_key"]

    # Predictions CSV must match saved model count and finite values
    preds = pd.read_csv(pred_path)
    assert len(preds) == res["metadata"]["aligned_sample_counts"]["test"]
    assert not preds.isna().any().any()

    # Ensemble metric computed on predictions.csv must match stored ensemble_rmse
    y_true = preds["y_true"].to_numpy()
    for row in summary:
        col = f"pred_{row['model_key']}"
        assert col in preds.columns
        m = compute_regression_metrics(y_true, preds[col].to_numpy())
        assert np.isclose(m["rmse"], row["ensemble_rmse"], atol=1e-2)
