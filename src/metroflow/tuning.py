"""
Validation-only hyperparameter and lookback optimization with comparable budgets.
Test data is NEVER accessed during lookback selection or hyperparameter tuning.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import keras
import numpy as np
import pandas as pd

from .config import CANDIDATE_LOOKBACKS, EXPERIMENTS_DIR
from .metrics import compute_regression_metrics
from .models import build_affn_model, build_mlp_model, set_global_seed
from .sequences import PreparedDataset, prepare_aligned_datasets


def _train_and_eval_val_neural(
    model: keras.Model,
    X_tr,
    y_tr_scaled: np.ndarray,
    X_val,
    y_val_scaled: np.ndarray,
    y_val_raw: np.ndarray,
    scaler_y,
    epochs: int = 35,
    batch_size: int = 64,
) -> Dict:
    """Train a Keras model with EarlyStopping + ReduceLROnPlateau and evaluate on Validation."""
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, min_delta=1e-4, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5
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

    val_pred_scaled = model.predict(X_val, batch_size=256, verbose=0).ravel()
    val_pred_raw = scaler_y.inverse_transform(val_pred_scaled.reshape(-1, 1)).ravel()
    metrics = compute_regression_metrics(y_val_raw, val_pred_raw)

    keras.backend.clear_session()
    return {
        "val_rmse": metrics["rmse"],
        "val_mae": metrics["mae"],
        "val_wape": metrics["wape"],
        "val_r2": metrics["r2"],
        "epochs_ran": int(len(hist.history.get("loss", []))),
        "train_time_sec": round(train_time, 3),
        "param_count": int(model.count_params()),
    }


def select_best_lookback(
    canonical_df: pd.DataFrame,
    split_boundaries: Dict,
    seed: int = 42,
    epochs: int = 16,
) -> Dict:
    """
    Evaluate candidate lookback windows {6, 12, 24, 48} on Validation RMSE
    across MLP, AFFN-GRU, and AFFN-LSTM using identical validation targets.
    """
    records: List[Dict] = []
    for L in CANDIDATE_LOOKBACKS:
        prep = prepare_aligned_datasets(canonical_df, split_boundaries, lookback=L)
        seq_dim = prep.X_seq["train"].shape[-1]
        cal_dim = prep.X_cal["train"].shape[-1]
        weather_dim = prep.X_weather["train"].shape[-1]
        tab_dim = prep.X_tab["train"].shape[-1]

        # 1. MLP reference
        set_global_seed(seed)
        mlp = build_mlp_model(tab_dim=tab_dim, hidden_units=(128, 64), dropout=0.2, learning_rate=1e-3)
        res_mlp = _train_and_eval_val_neural(
            mlp,
            prep.X_tab["train"],
            prep.y_scaled["train"],
            prep.X_tab["val"],
            prep.y_scaled["val"],
            prep.y_raw["val"],
            prep.scalers.scaler_y,
            epochs=epochs,
            batch_size=256,
        )
        records.append({"lookback": L, "model": "MLP", **res_mlp})
        print(f"  [Lookback L={L:2d}] MLP      val_rmse={res_mlp['val_rmse']:.2f} ({res_mlp['train_time_sec']}s)", flush=True)

        # 2. AFFN-GRU reference
        set_global_seed(seed)
        gru = build_affn_model(L, seq_dim, cal_dim, weather_dim, rnn_type="gru", units=64, fusion_dim=48)
        res_gru = _train_and_eval_val_neural(
            gru,
            [prep.X_seq["train"], prep.X_cal["train"], prep.X_weather["train"]],
            prep.y_scaled["train"],
            [prep.X_seq["val"], prep.X_cal["val"], prep.X_weather["val"]],
            prep.y_scaled["val"],
            prep.y_raw["val"],
            prep.scalers.scaler_y,
            epochs=epochs,
            batch_size=256,
        )
        records.append({"lookback": L, "model": "AFFN-GRU", **res_gru})
        print(f"  [Lookback L={L:2d}] AFFN-GRU val_rmse={res_gru['val_rmse']:.2f} ({res_gru['train_time_sec']}s)", flush=True)

        # 3. AFFN-LSTM reference
        set_global_seed(seed)
        lstm = build_affn_model(L, seq_dim, cal_dim, weather_dim, rnn_type="lstm", units=64, fusion_dim=48)
        res_lstm = _train_and_eval_val_neural(
            lstm,
            [prep.X_seq["train"], prep.X_cal["train"], prep.X_weather["train"]],
            prep.y_scaled["train"],
            [prep.X_seq["val"], prep.X_cal["val"], prep.X_weather["val"]],
            prep.y_scaled["val"],
            prep.y_raw["val"],
            prep.scalers.scaler_y,
            epochs=epochs,
            batch_size=256,
        )
        records.append({"lookback": L, "model": "AFFN-LSTM", **res_lstm})
        print(f"  [Lookback L={L:2d}] AFFN-LSTM val_rmse={res_lstm['val_rmse']:.2f} ({res_lstm['train_time_sec']}s)", flush=True)

    df_rec = pd.DataFrame(records)
    mean_by_l = df_rec.groupby("lookback")["val_rmse"].mean()
    best_lookback = int(mean_by_l.idxmin())

    return {
        "best_lookback": best_lookback,
        "mean_val_rmse_by_lookback": {int(k): round(float(v), 4) for k, v in mean_by_l.items()},
        "trials": records,
    }


def run_hyperparameter_search(
    prepared: PreparedDataset,
    seed: int = 42,
    epochs: int = 22,
) -> Dict:
    """
    Bounded Validation-only search with identical budgets (4 configs each)
    for MLP, AFFN-GRU, and AFFN-LSTM.
    """
    L = prepared.lookback
    seq_dim = prepared.X_seq["train"].shape[-1]
    cal_dim = prepared.X_cal["train"].shape[-1]
    weather_dim = prepared.X_weather["train"].shape[-1]
    tab_dim = prepared.X_tab["train"].shape[-1]

    mlp_configs = [
        {"hidden_units": (128, 64), "dropout": 0.15, "l2_reg": 1e-4, "learning_rate": 1e-3, "batch_size": 256},
        {"hidden_units": (256, 128), "dropout": 0.20, "l2_reg": 1e-4, "learning_rate": 1e-3, "batch_size": 256},
        {"hidden_units": (256, 128, 64), "dropout": 0.20, "l2_reg": 1e-4, "learning_rate": 5e-4, "batch_size": 256},
        {"hidden_units": (192, 96), "dropout": 0.15, "l2_reg": 1e-5, "learning_rate": 1e-3, "batch_size": 256},
    ]

    rnn_configs = [
        {"units": 48, "fusion_dim": 48, "num_layers": 1, "bidirectional": False, "dropout": 0.15, "learning_rate": 1e-3, "batch_size": 256},
        {"units": 64, "fusion_dim": 48, "num_layers": 1, "bidirectional": False, "dropout": 0.20, "learning_rate": 1e-3, "batch_size": 256},
        {"units": 64, "fusion_dim": 64, "num_layers": 1, "bidirectional": True, "dropout": 0.20, "learning_rate": 1e-3, "batch_size": 256},
        {"units": 96, "fusion_dim": 64, "num_layers": 1, "bidirectional": False, "dropout": 0.20, "learning_rate": 1e-3, "batch_size": 256},
    ]

    all_trials: List[Dict] = []

    # 1. MLP Search
    best_mlp_cfg, best_mlp_rmse = None, float("inf")
    for idx, cfg in enumerate(mlp_configs, start=1):
        set_global_seed(seed)
        m = build_mlp_model(
            tab_dim=tab_dim,
            hidden_units=cfg["hidden_units"],
            dropout=cfg["dropout"],
            l2_reg=cfg["l2_reg"],
            learning_rate=cfg["learning_rate"],
        )
        res = _train_and_eval_val_neural(
            m,
            prepared.X_tab["train"],
            prepared.y_scaled["train"],
            prepared.X_tab["val"],
            prepared.y_scaled["val"],
            prepared.y_raw["val"],
            prepared.scalers.scaler_y,
            epochs=epochs,
            batch_size=cfg["batch_size"],
        )
        trial = {"family": "existing_mlp", "trial_id": idx, "config": cfg, **res}
        all_trials.append(trial)
        print(f"  [HP existing_mlp #{idx}] val_rmse={res['val_rmse']:.2f} ({res['train_time_sec']}s)", flush=True)
        if res["val_rmse"] < best_mlp_rmse:
            best_mlp_rmse = res["val_rmse"]
            best_mlp_cfg = cfg

    # 2. AFFN-GRU & AFFN-LSTM Search (identical budget & candidate configs)
    best_rnn_cfgs: Dict[str, Dict] = {}
    for family, rnn_type in [("affn_gru", "gru"), ("affn_lstm", "lstm")]:
        best_cfg, best_rmse = None, float("inf")
        for idx, cfg in enumerate(rnn_configs, start=1):
            set_global_seed(seed)
            m = build_affn_model(
                lookback=L,
                seq_dim=seq_dim,
                cal_dim=cal_dim,
                weather_dim=weather_dim,
                rnn_type=rnn_type,
                units=cfg["units"],
                fusion_dim=cfg["fusion_dim"],
                num_layers=cfg["num_layers"],
                bidirectional=cfg["bidirectional"],
                dropout=cfg["dropout"],
                learning_rate=cfg["learning_rate"],
            )
            res = _train_and_eval_val_neural(
                m,
                [prepared.X_seq["train"], prep_x_cal := prepared.X_cal["train"], prepared.X_weather["train"]],
                prepared.y_scaled["train"],
                [prepared.X_seq["val"], prepared.X_cal["val"], prepared.X_weather["val"]],
                prepared.y_scaled["val"],
                prepared.y_raw["val"],
                prepared.scalers.scaler_y,
                epochs=epochs,
                batch_size=cfg["batch_size"],
            )
            trial = {"family": family, "trial_id": idx, "config": cfg, **res}
            all_trials.append(trial)
            print(f"  [HP {family} #{idx}] val_rmse={res['val_rmse']:.2f} ({res['train_time_sec']}s)", flush=True)
            if res["val_rmse"] < best_rmse:
                best_rmse = res["val_rmse"]
                best_cfg = cfg
        best_rnn_cfgs[family] = best_cfg

    summary = {
        "lookback": L,
        "selected_configs": {
            "existing_mlp": best_mlp_cfg,
            "affn_gru": best_rnn_cfgs["affn_gru"],
            "affn_lstm": best_rnn_cfgs["affn_lstm"],
        },
        "trials": all_trials,
    }
    return summary


def save_tuning_results(lookback_res: Dict, hp_res: Dict, out_dir: Path = EXPERIMENTS_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    combined = {"lookback_selection": lookback_res, "hyperparameter_search": hp_res}
    with open(out_dir / "tuning_results.json", "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)

    rows = []
    for t in hp_res["trials"]:
        rows.append(
            {
                "family": t["family"],
                "trial_id": t["trial_id"],
                "val_rmse": t["val_rmse"],
                "val_mae": t["val_mae"],
                "val_wape": t["val_wape"],
                "val_r2": t["val_r2"],
                "epochs_ran": t["epochs_ran"],
                "train_time_sec": t["train_time_sec"],
                "param_count": t["param_count"],
                "config_json": json.dumps(t["config"]),
            }
        )
    pd.DataFrame(rows).to_csv(out_dir / "tuning_results.csv", index=False)
