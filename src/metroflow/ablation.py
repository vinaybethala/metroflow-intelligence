"""
Systematic Ablation Study (Experiments A-E) quantifying the marginal contribution of:
- Exp A: Historical passenger flow only
- Exp B: Historical flow + temporal/calendar features
- Exp C: Historical flow + weather features
- Exp D: Historical flow + temporal + weather (ordinary concatenation)
- Exp E: Historical flow + temporal + weather (Learnable Adaptive Feature Fusion - AFFN)

Evaluated for both GRU and LSTM across multiple seeds under identical splits and horizon.
"""
from __future__ import annotations

import json
import time
from typing import Dict, List

import keras
import numpy as np
import pandas as pd

from .config import DEFAULT_DATASET_PATH, EXPERIMENTS_DIR, ensure_directories
from .data import compute_chronological_split_boundaries, prepare_canonical_hourly_dataframe
from .metrics import compute_regression_metrics, relative_rmse_reduction
from .models import build_affn_model, build_standard_rnn_model, set_global_seed
from .sequences import prepare_aligned_datasets


def _mask_seq_features(X_seq: np.ndarray, seq_cols: List[str], keep_prefixes: tuple[str, ...]) -> np.ndarray:
    """Select only the feature channels in `X_seq` matching `keep_prefixes`."""
    keep_idx = [i for i, name in enumerate(seq_cols) if any(name.startswith(p) for p in keep_prefixes)]
    return X_seq[:, :, keep_idx]


def run_ablation_study(
    dataset_path=DEFAULT_DATASET_PATH,
    lookback: int = 24,
    gru_cfg: Dict | None = None,
    lstm_cfg: Dict | None = None,
    seeds: List[int] = (42, 123, 2026),
    epochs: int = 35,
) -> Dict:
    """
    Runs Experiments A-E for both GRU and LSTM on identical aligned Test timestamps.
    """
    ensure_directories()
    canonical = prepare_canonical_hourly_dataframe(dataset_path)
    boundaries = compute_chronological_split_boundaries(canonical)
    prepared = prepare_aligned_datasets(canonical, boundaries, lookback=lookback)

    y_val_raw = prepared.y_raw["val"]
    y_test_raw = prepared.y_raw["test"]
    train_std = float(np.std(prepared.y_raw["train"]))
    train_range = float(np.max(prepared.y_raw["train"]) - np.min(prepared.y_raw["train"]))

    g_cfg = gru_cfg or {"units": 64, "fusion_dim": 48, "num_layers": 1, "bidirectional": False, "dropout": 0.2, "learning_rate": 1e-3, "batch_size": 256}
    l_cfg = lstm_cfg or {"units": 64, "fusion_dim": 48, "num_layers": 1, "bidirectional": False, "dropout": 0.2, "learning_rate": 1e-3, "batch_size": 256}

    # Flow-only sequence channels vs Flow+Cal vs Flow+Weather vs Full
    flow_prefixes = ("flow_input", "flow_diff_1h", "flow_diff_24h", "flow_lag_168h_ctx", "is_observed")
    cal_prefixes = ("hour_", "dow_", "is_weekend", "is_holiday_flag")

    X_seq_flow = {
        s: _mask_seq_features(prepared.X_seq[s], prepared.seq_feature_names, flow_prefixes)
        for s in ("train", "val", "test")
    }
    X_seq_flow_cal = {
        s: _mask_seq_features(prepared.X_seq[s], prepared.seq_feature_names, flow_prefixes + cal_prefixes)
        for s in ("train", "val", "test")
    }
    X_seq_flow_weather = {
        s: _mask_seq_features(
            prepared.X_seq[s],
            prepared.seq_feature_names,
            tuple(
                c for c in prepared.seq_feature_names
                if not any(c.startswith(p) for p in cal_prefixes)
            ),
        )
        for s in ("train", "val", "test")
    }

    experiments_spec = [
        ("Exp A", "Historical Flow Only", X_seq_flow, False, False, "concat"),
        ("Exp B", "Historical Flow + Temporal/Calendar", X_seq_flow_cal, True, False, "concat"),
        ("Exp C", "Historical Flow + Weather", X_seq_flow_weather, False, True, "concat"),
        ("Exp D", "Flow + Temporal + Weather (Concat)", prepared.X_seq, True, True, "concat"),
        ("Exp E", "Flow + Temporal + Weather (AFFN Fusion)", prepared.X_seq, True, True, "affn"),
    ]

    cal_dim = prepared.X_cal["train"].shape[-1]
    weather_dim = prepared.X_weather["train"].shape[-1]

    raw_rows: List[Dict] = []

    for rnn_type, cfg in [("GRU", g_cfg), ("LSTM", l_cfg)]:
        for exp_code, exp_label, seq_dict, use_cal, use_weather, mode in experiments_spec:
            seq_dim = seq_dict["train"].shape[-1]
            for seed in seeds:
                set_global_seed(seed)
                if mode == "concat":
                    model = build_standard_rnn_model(
                        lookback=lookback,
                        seq_dim=seq_dim,
                        cal_dim=cal_dim,
                        weather_dim=weather_dim,
                        rnn_type=rnn_type.lower(),
                        units=cfg["units"],
                        num_layers=cfg["num_layers"],
                        bidirectional=cfg["bidirectional"],
                        dropout=cfg["dropout"],
                        learning_rate=cfg["learning_rate"],
                        include_cal=use_cal,
                        include_weather=use_weather,
                    )
                else:
                    model = build_affn_model(
                        lookback=lookback,
                        seq_dim=seq_dim,
                        cal_dim=cal_dim,
                        weather_dim=weather_dim,
                        rnn_type=rnn_type.lower(),
                        units=cfg["units"],
                        fusion_dim=cfg["fusion_dim"],
                        num_layers=cfg["num_layers"],
                        bidirectional=cfg["bidirectional"],
                        dropout=cfg["dropout"],
                        learning_rate=cfg["learning_rate"],
                    )

                callbacks = [
                    keras.callbacks.EarlyStopping(
                        monitor="val_loss", patience=4, min_delta=1e-4, restore_best_weights=True
                    ),
                    keras.callbacks.ReduceLROnPlateau(
                        monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5
                    ),
                ]
                X_tr = [seq_dict["train"], prepared.X_cal["train"], prepared.X_weather["train"]]
                X_val = [seq_dict["val"], prepared.X_cal["val"], prepared.X_weather["val"]]
                X_te = [seq_dict["test"], prepared.X_cal["test"], prepared.X_weather["test"]]

                t0 = time.perf_counter()
                model.fit(
                    X_tr,
                    prepared.y_scaled["train"],
                    validation_data=(X_val, prepared.y_scaled["val"]),
                    epochs=epochs,
                    batch_size=cfg.get("batch_size", 128),
                    callbacks=callbacks,
                    verbose=0,
                )
                train_time = time.perf_counter() - t0
                pred_scaled = model.predict(X_te, batch_size=256, verbose=0).ravel()
                pred_raw = prepared.scalers.scaler_y.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()
                m = compute_regression_metrics(y_test_raw, pred_raw, train_std, train_range)
                params = int(model.count_params())
                keras.backend.clear_session()

                raw_rows.append(
                    {
                        "rnn_type": rnn_type,
                        "experiment_code": exp_code,
                        "configuration": exp_label,
                        "seed": seed,
                        "rmse": m["rmse"],
                        "mae": m["mae"],
                        "wape": m["wape"],
                        "r2": m["r2"],
                        "param_count": params,
                        "train_time_sec": round(train_time, 3),
                    }
                )
                print(f"  [Ablation {rnn_type} {exp_code} seed={seed}] test_rmse={m['rmse']:.2f} ({round(train_time, 2)}s)", flush=True)

    df_raw = pd.DataFrame(raw_rows)
    agg_rows: List[Dict] = []
    for rnn_type in ("GRU", "LSTM"):
        sub_r = df_raw[df_raw["rnn_type"] == rnn_type]
        exp_a_rmse = float(sub_r[sub_r["experiment_code"] == "Exp A"]["rmse"].mean())
        for exp_code, exp_label, _, _, _, _ in experiments_spec:
            sub = sub_r[sub_r["experiment_code"] == exp_code]
            mean_rmse = float(sub["rmse"].mean())
            agg_rows.append(
                {
                    "rnn_type": rnn_type,
                    "experiment_code": exp_code,
                    "configuration": exp_label,
                    "num_seeds": int(len(sub)),
                    "rmse_mean": round(mean_rmse, 4),
                    "rmse_std": round(float(sub["rmse"].std(ddof=0)), 4),
                    "mae_mean": round(float(sub["mae"].mean()), 4),
                    "mae_std": round(float(sub["mae"].std(ddof=0)), 4),
                    "wape_mean": round(float(sub["wape"].mean()), 4),
                    "r2_mean": round(float(sub["r2"].mean()), 6),
                    "rel_gain_vs_exp_a_pct": round(relative_rmse_reduction(exp_a_rmse, mean_rmse), 2),
                    "param_count": int(sub["param_count"].iloc[0]),
                    "train_time_mean_sec": round(float(sub["train_time_sec"].mean()), 3),
                }
            )

    df_agg = pd.DataFrame(agg_rows)
    df_raw.to_csv(EXPERIMENTS_DIR / "ablation_per_seed.csv", index=False)
    df_agg.to_csv(EXPERIMENTS_DIR / "ablation_results.csv", index=False)

    payload = {
        "lookback_hours": lookback,
        "seeds": list(seeds),
        "ablation_summary": agg_rows,
        "ablation_per_seed": raw_rows,
    }
    with open(EXPERIMENTS_DIR / "ablation_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload
