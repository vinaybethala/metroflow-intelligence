"""
Reproducible multi-seed experimental evaluation pipeline, dynamic best-model selection,
checkpoint persistence (.keras / .joblib), and paired block-bootstrap statistical tests.
"""
from __future__ import annotations

import json
import platform
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import joblib
import keras
import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf
import xgboost

from .baselines import (
    run_statistical_baselines,
    train_random_forest_baseline,
    train_xgboost_baseline,
)
from .config import (
    ARTIFACTS_DIR,
    DEFAULT_DATASET_PATH,
    EXPERIMENTS_DIR,
    EXPERIMENT_VERSION,
    MODEL_DISPLAY_NAMES,
    MODELS_DIR,
    PRIMARY_MODEL_KEYS,
    RANDOM_SEEDS,
    compute_config_fingerprint,
    compute_file_sha256,
    ensure_directories,
)
from .data import compute_chronological_split_boundaries, prepare_canonical_hourly_dataframe
from .error_analysis import compute_regime_error_analysis
from .metrics import (
    compute_regression_metrics,
    paired_block_bootstrap_rmse_test,
    relative_rmse_reduction,
)
from .models import build_affn_model, build_mlp_model, build_standard_rnn_model, set_global_seed
from .sequences import PreparedDataset, prepare_aligned_datasets


def _find_param_matched_lstm_units(
    lookback: int,
    seq_dim: int,
    cal_dim: int,
    weather_dim: int,
    target_params: int,
    fusion_dim: int,
    num_layers: int,
    bidirectional: bool,
    dropout: float,
) -> int:
    """Find LSTM hidden units closest in total parameter count to AFFN-GRU."""
    best_u, best_diff = 48, float("inf")
    for candidate_u in range(24, 129, 4):
        m = build_affn_model(
            lookback=lookback,
            seq_dim=seq_dim,
            cal_dim=cal_dim,
            weather_dim=weather_dim,
            rnn_type="lstm",
            units=candidate_u,
            fusion_dim=fusion_dim,
            num_layers=num_layers,
            bidirectional=bidirectional,
            dropout=dropout,
        )
        diff = abs(int(m.count_params()) - int(target_params))
        keras.backend.clear_session()
        if diff < best_diff:
            best_diff = diff
            best_u = candidate_u
    return best_u


def _extract_affn_attention_summary(model: keras.Model, X_val_inputs, X_test_inputs) -> Dict:
    """Extract mean learned modality attention weights (Flow, Calendar, Weather) on Test."""
    try:
        fusion_layer = model.get_layer("adaptive_fusion")
        probe_model = keras.Model(
            inputs=model.inputs,
            outputs=fusion_layer(
                [
                    model.get_layer("flow_proj_ln").output,
                    model.get_layer("cal_proj_ln").output,
                    model.get_layer("weather_proj_ln").output,
                ],
                return_weights=True,
            ),
        )
        _, alpha_test = probe_model.predict(X_test_inputs, batch_size=256, verbose=0)
        mean_w = np.mean(alpha_test, axis=0)
        std_w = np.std(alpha_test, axis=0)
        return {
            "flow_mean": round(float(mean_w[0]), 4),
            "calendar_mean": round(float(mean_w[1]), 4),
            "weather_mean": round(float(mean_w[2]), 4),
            "flow_std": round(float(std_w[0]), 4),
            "calendar_std": round(float(std_w[1]), 4),
            "weather_std": round(float(std_w[2]), 4),
        }
    except Exception as exc:
        return {"error": str(exc)}


def _train_neural_single_seed(
    model_fn,
    X_tr,
    y_tr_scaled: np.ndarray,
    X_val,
    y_val_scaled: np.ndarray,
    y_val_raw: np.ndarray,
    X_te,
    y_te_raw: np.ndarray,
    scaler_y,
    checkpoint_path: Path,
    epochs: int,
    batch_size: int,
) -> Dict:
    """Train one neural model seed with EarlyStopping, LR scheduling, and best-val checkpointing."""
    model = model_fn()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, min_delta=1e-4, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path), monitor="val_loss", save_best_only=True
        ),
    ]
    t0 = time.perf_counter()
    hist = model.fit(
        X_tr,
        y_tr_scaled,
        validation_data=(X_val, y_val_scaled),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=0,
    )
    train_time = time.perf_counter() - t0

    # Reload best validation checkpoint explicitly to guarantee saved artifact consistency
    best_model = keras.models.load_model(checkpoint_path)

    val_pred_scaled = best_model.predict(X_val, batch_size=256, verbose=0).ravel()
    val_pred = scaler_y.inverse_transform(val_pred_scaled.reshape(-1, 1)).ravel()

    t1 = time.perf_counter()
    test_pred_scaled = best_model.predict(X_te, batch_size=256, verbose=0).ravel()
    test_pred = scaler_y.inverse_transform(test_pred_scaled.reshape(-1, 1)).ravel()
    infer_time = time.perf_counter() - t1

    val_metrics = compute_regression_metrics(y_val_raw, val_pred)
    test_metrics = compute_regression_metrics(y_te_raw, test_pred)

    history_dict = {k: [round(float(x), 6) for x in v] for k, v in hist.history.items()}
    param_count = int(best_model.count_params())

    attn_weights = None
    if "AFFN" in best_model.name:
        attn_weights = _extract_affn_attention_summary(best_model, X_val, X_te)

    keras.backend.clear_session()
    return {
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "val_pred": val_pred,
        "test_pred": test_pred,
        "train_time_sec": round(train_time, 3),
        "infer_time_sec": round(infer_time, 4),
        "param_count": param_count,
        "epochs_ran": int(len(history_dict.get("loss", []))),
        "history": history_dict,
        "attention_weights": attn_weights,
    }


def run_full_benchmark(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    lookback: int = 24,
    selected_configs: Dict | None = None,
    seeds: List[int] = RANDOM_SEEDS,
    epochs: int = 40,
) -> Dict:
    """
    Executes the complete reproducible multi-seed experimental suite across all baselines
    and deep learning architectures, saving verified models, artifacts, and summaries.
    """
    ensure_directories()
    canonical = prepare_canonical_hourly_dataframe(dataset_path)
    boundaries = compute_chronological_split_boundaries(canonical)
    prepared: PreparedDataset = prepare_aligned_datasets(canonical, boundaries, lookback=lookback)

    # Save preprocessing & scaler artifacts
    joblib.dump(prepared.preprocessor, ARTIFACTS_DIR / "preprocessor.joblib")
    prepared.scalers.save(ARTIFACTS_DIR / "scalers.joblib")

    y_val_raw = prepared.y_raw["val"]
    y_test_raw = prepared.y_raw["test"]
    train_std = float(np.std(prepared.y_raw["train"]))
    train_range = float(np.max(prepared.y_raw["train"]) - np.min(prepared.y_raw["train"]))

    L = prepared.lookback
    seq_dim = prepared.X_seq["train"].shape[-1]
    cal_dim = prepared.X_cal["train"].shape[-1]
    weather_dim = prepared.X_weather["train"].shape[-1]
    tab_dim = prepared.X_tab["train"].shape[-1]

    # Default or tuned configs (all from Validation only)
    cfg = selected_configs or {}
    mlp_cfg = cfg.get(
        "existing_mlp",
        {"hidden_units": [192, 96], "dropout": 0.15, "l2_reg": 1e-5, "learning_rate": 1e-3, "batch_size": 256},
    )
    gru_cfg = cfg.get(
        "affn_gru",
        {"units": 64, "fusion_dim": 48, "num_layers": 1, "bidirectional": False, "dropout": 0.2, "learning_rate": 1e-3, "batch_size": 256},
    )
    lstm_cfg = cfg.get(
        "affn_lstm",
        {"units": 64, "fusion_dim": 48, "num_layers": 1, "bidirectional": False, "dropout": 0.2, "learning_rate": 1e-3, "batch_size": 256},
    )

    # Compute parameter count of AFFN-GRU to construct parameter-matched AFFN-LSTM
    tmp_gru = build_affn_model(
        lookback=L,
        seq_dim=seq_dim,
        cal_dim=cal_dim,
        weather_dim=weather_dim,
        rnn_type="gru",
        units=gru_cfg["units"],
        fusion_dim=gru_cfg["fusion_dim"],
        num_layers=gru_cfg["num_layers"],
        bidirectional=gru_cfg["bidirectional"],
        dropout=gru_cfg["dropout"],
    )
    gru_params = int(tmp_gru.count_params())
    keras.backend.clear_session()
    matched_lstm_units = _find_param_matched_lstm_units(
        lookback=L,
        seq_dim=seq_dim,
        cal_dim=cal_dim,
        weather_dim=weather_dim,
        target_params=gru_params,
        fusion_dim=gru_cfg["fusion_dim"],
        num_layers=gru_cfg["num_layers"],
        bidirectional=gru_cfg["bidirectional"],
        dropout=gru_cfg["dropout"],
    )

    per_seed_records: List[Dict] = []
    mean_test_predictions: Dict[str, np.ndarray] = {}
    mean_val_predictions: Dict[str, np.ndarray] = {}
    representative_histories: Dict[str, Dict] = {}
    attention_summaries: Dict[str, Dict] = {}
    best_val_ckpt_info: Dict[str, Dict] = {}

    # ------------------------------------------------------------------
    # 1. Deterministic Statistical Baselines
    # ------------------------------------------------------------------
    stat_res = run_statistical_baselines(prepared)
    for key, res in stat_res.items():
        val_m = compute_regression_metrics(y_val_raw, res["val_pred"], train_std, train_range)
        test_m = compute_regression_metrics(y_test_raw, res["test_pred"], train_std, train_range)
        mean_val_predictions[key] = res["val_pred"]
        mean_test_predictions[key] = res["test_pred"]
        per_seed_records.append(
            {
                "model_key": key,
                "display_name": MODEL_DISPLAY_NAMES[key],
                "seed": 0,
                "val_rmse": val_m["rmse"],
                "val_mae": val_m["mae"],
                "rmse": test_m["rmse"],
                "mae": test_m["mae"],
                "mse": test_m["mse"],
                "mape": test_m["mape"],
                "smape": test_m["smape"],
                "wape": test_m["wape"],
                "r2": test_m["r2"],
                "nrmse_std": test_m["nrmse_std"],
                "nrmse_range": test_m["nrmse_range"],
                "train_time_sec": res["train_time_sec"],
                "infer_time_sec": res["infer_time_sec"],
                "param_count": res["param_count"],
                "epochs_ran": 0,
                "mape_evaluated_count": test_m["mape_evaluated_count"],
                "mape_excluded_zero_count": test_m["mape_excluded_zero_count"],
            }
        )

    # ------------------------------------------------------------------
    # 2. Strong Baseline: XGBoost (Multi-Seed)
    # ------------------------------------------------------------------
    for key, trainer_fn in [("xgboost", train_xgboost_baseline)]:
        seed_val_preds, seed_test_preds = [], []
        best_val_rmse = float("inf")
        best_model_obj = None
        for seed in seeds:
            out = trainer_fn(prepared, seed=seed)
            val_m = compute_regression_metrics(y_val_raw, out["val_pred"], train_std, train_range)
            test_m = compute_regression_metrics(y_test_raw, out["test_pred"], train_std, train_range)
            seed_val_preds.append(out["val_pred"])
            seed_test_preds.append(out["test_pred"])
            if val_m["rmse"] < best_val_rmse:
                best_val_rmse = val_m["rmse"]
                best_model_obj = out["model"]
            per_seed_records.append(
                {
                    "model_key": key,
                    "display_name": MODEL_DISPLAY_NAMES[key],
                    "seed": seed,
                    "val_rmse": val_m["rmse"],
                    "val_mae": val_m["mae"],
                    "rmse": test_m["rmse"],
                    "mae": test_m["mae"],
                    "mse": test_m["mse"],
                    "mape": test_m["mape"],
                    "smape": test_m["smape"],
                    "wape": test_m["wape"],
                    "r2": test_m["r2"],
                    "nrmse_std": test_m["nrmse_std"],
                    "nrmse_range": test_m["nrmse_range"],
                    "train_time_sec": out["train_time_sec"],
                    "infer_time_sec": out["infer_time_sec"],
                    "param_count": out["param_count"],
                    "epochs_ran": out.get("best_iteration", 0),
                    "mape_evaluated_count": test_m["mape_evaluated_count"],
                    "mape_excluded_zero_count": test_m["mape_excluded_zero_count"],
                }
            )
        mean_val_predictions[key] = np.mean(seed_val_preds, axis=0)
        mean_test_predictions[key] = np.mean(seed_test_preds, axis=0)
        joblib.dump(best_model_obj, MODELS_DIR / f"{key}.joblib")

    # ------------------------------------------------------------------
    # 3. Neural Forecasting Models (5 Seeds Each)
    # ------------------------------------------------------------------
    neural_specs = [
        (
            "existing_mlp",
            "tabular",
            lambda: build_mlp_model(
                tab_dim=tab_dim,
                hidden_units=tuple(mlp_cfg["hidden_units"]),
                dropout=mlp_cfg["dropout"],
                l2_reg=mlp_cfg.get("l2_reg", 1e-4),
                learning_rate=mlp_cfg["learning_rate"],
            ),
            mlp_cfg.get("batch_size", 256),
        ),
        (
            "std_gru",
            "multi",
            lambda: build_standard_rnn_model(
                lookback=L,
                seq_dim=seq_dim,
                cal_dim=cal_dim,
                weather_dim=weather_dim,
                rnn_type="gru",
                units=gru_cfg["units"],
                num_layers=gru_cfg["num_layers"],
                bidirectional=gru_cfg["bidirectional"],
                dropout=gru_cfg["dropout"],
                learning_rate=gru_cfg["learning_rate"],
            ),
            gru_cfg.get("batch_size", 256),
        ),
        (
            "std_lstm",
            "multi",
            lambda: build_standard_rnn_model(
                lookback=L,
                seq_dim=seq_dim,
                cal_dim=cal_dim,
                weather_dim=weather_dim,
                rnn_type="lstm",
                units=lstm_cfg["units"],
                num_layers=lstm_cfg["num_layers"],
                bidirectional=lstm_cfg["bidirectional"],
                dropout=lstm_cfg["dropout"],
                learning_rate=lstm_cfg["learning_rate"],
            ),
            lstm_cfg.get("batch_size", 256),
        ),
        (
            "affn_gru",
            "multi",
            lambda: build_affn_model(
                lookback=L,
                seq_dim=seq_dim,
                cal_dim=cal_dim,
                weather_dim=weather_dim,
                rnn_type="gru",
                units=gru_cfg["units"],
                fusion_dim=gru_cfg["fusion_dim"],
                num_layers=gru_cfg["num_layers"],
                bidirectional=gru_cfg["bidirectional"],
                dropout=gru_cfg["dropout"],
                learning_rate=gru_cfg["learning_rate"],
            ),
            gru_cfg.get("batch_size", 256),
        ),
        (
            "affn_lstm",
            "multi",
            lambda: build_affn_model(
                lookback=L,
                seq_dim=seq_dim,
                cal_dim=cal_dim,
                weather_dim=weather_dim,
                rnn_type="lstm",
                units=lstm_cfg["units"],
                fusion_dim=lstm_cfg["fusion_dim"],
                num_layers=lstm_cfg["num_layers"],
                bidirectional=lstm_cfg["bidirectional"],
                dropout=lstm_cfg["dropout"],
                learning_rate=lstm_cfg["learning_rate"],
            ),
            lstm_cfg.get("batch_size", 256),
        ),
    ]

    X_tr_multi = [prepared.X_seq["train"], prepared.X_cal["train"], prepared.X_weather["train"]]
    X_val_multi = [prepared.X_seq["val"], prepared.X_cal["val"], prepared.X_weather["val"]]
    X_te_multi = [prepared.X_seq["test"], prepared.X_cal["test"], prepared.X_weather["test"]]

    for key, mode, builder, batch_sz in neural_specs:
        seed_val_preds, seed_test_preds = [], []
        best_val_rmse = float("inf")
        best_seed_ckpt = None
        best_seed_num = None
        best_history = None
        seed_attns = []

        X_tr = prepared.X_tab["train"] if mode == "tabular" else X_tr_multi
        X_val = prepared.X_tab["val"] if mode == "tabular" else X_val_multi
        X_te = prepared.X_tab["test"] if mode == "tabular" else X_te_multi

        for seed in seeds:
            set_global_seed(seed)
            ckpt_dir = Path(tempfile.gettempdir()) / "metroflow_ckpts"
            ckpt = ckpt_dir / f"{key}_seed{seed}.keras"
            out = _train_neural_single_seed(
                builder,
                X_tr,
                prepared.y_scaled["train"],
                X_val,
                prepared.y_scaled["val"],
                y_val_raw,
                X_te,
                y_test_raw,
                prepared.scalers.scaler_y,
                ckpt,
                epochs=epochs,
                batch_size=batch_sz,
            )
            val_m = out["val_metrics"]
            test_m = out["test_metrics"]
            seed_val_preds.append(out["val_pred"])
            seed_test_preds.append(out["test_pred"])

            if out["attention_weights"] and "flow_mean" in out["attention_weights"]:
                seed_attns.append(out["attention_weights"])

            if val_m["rmse"] < best_val_rmse:
                best_val_rmse = val_m["rmse"]
                best_seed_ckpt = ckpt
                best_seed_num = seed
                best_history = out["history"]

            per_seed_records.append(
                {
                    "model_key": key,
                    "display_name": MODEL_DISPLAY_NAMES[key],
                    "seed": seed,
                    "val_rmse": val_m["rmse"],
                    "val_mae": val_m["mae"],
                    "rmse": test_m["rmse"],
                    "mae": test_m["mae"],
                    "mse": test_m["mse"],
                    "mape": test_m["mape"],
                    "smape": test_m["smape"],
                    "wape": test_m["wape"],
                    "r2": test_m["r2"],
                    "nrmse_std": test_m["nrmse_std"],
                    "nrmse_range": test_m["nrmse_range"],
                    "train_time_sec": out["train_time_sec"],
                    "infer_time_sec": out["infer_time_sec"],
                    "param_count": out["param_count"],
                    "epochs_ran": out["epochs_ran"],
                    "mape_evaluated_count": test_m["mape_evaluated_count"],
                    "mape_excluded_zero_count": test_m["mape_excluded_zero_count"],
                }
            )
            print(f"  [{key} seed={seed}] val_rmse={val_m['rmse']:.2f} test_rmse={test_m['rmse']:.2f} ({out['train_time_sec']}s)", flush=True)

        # Promote best validation-checkpoint .keras to canonical model artifact path
        canonical_model_path = MODELS_DIR / f"{key}.keras"
        if best_seed_ckpt and best_seed_ckpt.exists():
            canonical_model_path.write_bytes(best_seed_ckpt.read_bytes())

        mean_val_predictions[key] = np.mean(seed_val_preds, axis=0)
        mean_test_predictions[key] = np.mean(seed_test_preds, axis=0)
        representative_histories[key] = best_history or {}
        best_val_ckpt_info[key] = {
            "best_val_seed": int(best_seed_num),
            "best_val_rmse": round(float(best_val_rmse), 4),
            "model_path": str(canonical_model_path.relative_to(MODELS_DIR.parent)),
        }
        if seed_attns:
            attention_summaries[key] = {
                "flow_mean": round(float(np.mean([a["flow_mean"] for a in seed_attns])), 4),
                "calendar_mean": round(float(np.mean([a["calendar_mean"] for a in seed_attns])), 4),
                "weather_mean": round(float(np.mean([a["weather_mean"] for a in seed_attns])), 4),
            }

    # ------------------------------------------------------------------
    # 4. Aggregate Multi-Seed Summaries & Dynamic Best-Model Selection
    # ------------------------------------------------------------------
    df_seeds = pd.DataFrame(per_seed_records)
    agg_rows: List[Dict] = []
    for key in dict.fromkeys(df_seeds["model_key"].tolist()):
        sub = df_seeds[df_seeds["model_key"] == key]
        ens_m = compute_regression_metrics(y_test_raw, mean_test_predictions[key], train_std, train_range)
        agg_rows.append(
            {
                "model_key": key,
                "display_name": MODEL_DISPLAY_NAMES[key],
                "is_primary": key in PRIMARY_MODEL_KEYS,
                "num_runs": int(len(sub)),
                "val_rmse_mean": round(float(sub["val_rmse"].mean()), 4),
                "val_rmse_std": round(float(sub["val_rmse"].std(ddof=0)), 4),
                "rmse_mean": round(float(sub["rmse"].mean()), 4),
                "rmse_std": round(float(sub["rmse"].std(ddof=0)), 4),
                "mae_mean": round(float(sub["mae"].mean()), 4),
                "mae_std": round(float(sub["mae"].std(ddof=0)), 4),
                "mse_mean": round(float(sub["mse"].mean()), 2),
                "mape_mean": round(float(sub["mape"].mean()), 4),
                "mape_std": round(float(sub["mape"].std(ddof=0)), 4),
                "smape_mean": round(float(sub["smape"].mean()), 4),
                "wape_mean": round(float(sub["wape"].mean()), 4),
                "r2_mean": round(float(sub["r2"].mean()), 6),
                "nrmse_std_mean": round(float(sub["nrmse_std"].mean()), 6),
                "nrmse_range_mean": round(float(sub["nrmse_range"].mean()), 6),
                "ensemble_rmse": ens_m["rmse"],
                "ensemble_mae": ens_m["mae"],
                "ensemble_r2": ens_m["r2"],
                "train_time_mean_sec": round(float(sub["train_time_sec"].mean()), 3),
                "infer_time_mean_sec": round(float(sub["infer_time_sec"].mean()), 4),
                "param_count": int(sub["param_count"].iloc[0]),
                "mape_evaluated_count": int(sub["mape_evaluated_count"].iloc[0]),
                "mape_excluded_zero_count": int(sub["mape_excluded_zero_count"].iloc[0]),
            }
        )

    df_agg = pd.DataFrame(agg_rows).sort_values("rmse_mean", ascending=True).reset_index(drop=True)
    df_agg["rank"] = np.arange(1, len(df_agg) + 1)

    mlp_mean_rmse = float(df_agg.loc[df_agg["model_key"] == "existing_mlp", "rmse_mean"].iloc[0])
    pers_mean_rmse = float(df_agg.loc[df_agg["model_key"] == "persistence", "rmse_mean"].iloc[0])
    df_agg["rel_gain_vs_mlp_pct"] = df_agg["rmse_mean"].apply(
        lambda r: round(relative_rmse_reduction(mlp_mean_rmse, r), 2)
    )
    df_agg["rel_gain_vs_persistence_pct"] = df_agg["rmse_mean"].apply(
        lambda r: round(relative_rmse_reduction(pers_mean_rmse, r), 2)
    )

    best_overall = df_agg.iloc[0].to_dict()
    primary_df = df_agg[df_agg["is_primary"]].sort_values("rmse_mean", ascending=True)
    best_primary = primary_df.iloc[0].to_dict()
    best_val_selected = df_agg.sort_values("val_rmse_mean", ascending=True).iloc[0].to_dict()
    fastest_learned = (
        df_agg[~df_agg["model_key"].isin(["persistence", "seasonal_naive_24", "seasonal_naive_168", "historical_avg"])]
        .sort_values("train_time_mean_sec", ascending=True)
        .iloc[0]
        .to_dict()
    )

    # ------------------------------------------------------------------
    # 5. Paired Block-Bootstrap Comparisons (24h Blocks)
    # ------------------------------------------------------------------
    comparisons_to_test = [
        ("affn_gru", "affn_lstm"),
        ("affn_gru", "affn_lstm_matched"),
        ("affn_gru", "existing_mlp"),
        ("affn_lstm", "existing_mlp"),
        ("affn_gru", "std_gru"),
        ("affn_lstm", "std_lstm"),
        ("xgboost", "affn_gru"),
        ("xgboost", "affn_lstm"),
    ]
    bootstrap_tests = {}
    for a, b in comparisons_to_test:
        if a in mean_test_predictions and b in mean_test_predictions:
            bootstrap_tests[f"{a}_vs_{b}"] = paired_block_bootstrap_rmse_test(
                y_test_raw, mean_test_predictions[a], mean_test_predictions[b], block_size=24, n_bootstrap=1000
            )

    # ------------------------------------------------------------------
    # 6. Detailed Regime Error Analysis
    # ------------------------------------------------------------------
    analysis_models = {
        k: mean_test_predictions[k]
        for k in ["persistence", "xgboost", "existing_mlp", "std_gru", "std_lstm", "affn_gru", "affn_lstm"]
        if k in mean_test_predictions
    }
    error_analysis = compute_regime_error_analysis(
        y_test_raw, analysis_models, prepared.raw_test_weather_context
    )

    # ------------------------------------------------------------------
    # 7. Persist Predictions, Histories, Metadata, and Summary Tables
    # ------------------------------------------------------------------
    pred_df = pd.DataFrame(
        {
            "date_time": pd.DatetimeIndex(prepared.timestamps["test"]).astype(str),
            "y_true": y_test_raw,
        }
    )
    for k, arr in mean_test_predictions.items():
        pred_df[f"pred_{k}"] = np.round(arr, 3)

    experiment_id = f"exp_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    metadata = {
        "experiment_id": experiment_id,
        "experiment_version": EXPERIMENT_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(dataset_path),
        "dataset_sha256": compute_file_sha256(dataset_path),
        "config_fingerprint": compute_config_fingerprint({"lookback": L, "seeds": list(seeds)}),
        "lookback_hours": L,
        "forecast_horizon_hours": 1,
        "random_seeds": list(seeds),
        "split_boundaries": {k: str(v) for k, v in boundaries.items() if not k.endswith("_ts")},
        "aligned_sample_counts": {
            "train": int(len(prepared.y_raw["train"])),
            "val": int(len(prepared.y_raw["val"])),
            "test": int(len(prepared.y_raw["test"])),
        },
        "feature_dimensions": {
            "seq_dim": seq_dim,
            "cal_dim": cal_dim,
            "weather_dim": weather_dim,
            "tab_dim": tab_dim,
        },
        "selected_hyperparameters": {
            "existing_mlp": mlp_cfg,
            "affn_gru": gru_cfg,
            "affn_lstm": lstm_cfg,
            "affn_lstm_matched_units": matched_lstm_units,
        },
        "software_versions": {
            "python": platform.python_version(),
            "tensorflow": tf.__version__,
            "keras": keras.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "checkpoints": best_val_ckpt_info,
    }

    summary_payload = {
        "metadata": metadata,
        "dynamic_selection": {
            "primary_metric": "rmse_mean (Test, original passenger/hour units)",
            "best_overall_model": best_overall,
            "best_primary_model": best_primary,
            "best_validation_selected_model": best_val_selected,
            "most_efficient_learned_model": fastest_learned,
        },
        "model_summary": df_agg.to_dict(orient="records"),
        "bootstrap_comparisons": bootstrap_tests,
        "attention_weights": attention_summaries,
        "error_analysis": error_analysis,
        "training_histories": representative_histories,
    }

    df_seeds.to_csv(EXPERIMENTS_DIR / "per_seed_results.csv", index=False)
    df_agg.to_csv(EXPERIMENTS_DIR / "model_comparison.csv", index=False)
    pred_df.to_csv(EXPERIMENTS_DIR / "predictions.csv", index=False)
    with open(EXPERIMENTS_DIR / "research_results.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    with open(EXPERIMENTS_DIR / "experiment_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    df_agg.to_csv(EXPERIMENTS_DIR / "research_results.csv", index=False)

    return summary_payload
