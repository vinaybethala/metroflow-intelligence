"""
Statistical, naive, and tree-ensemble forecasting baselines evaluated on identical aligned targets.
"""
from __future__ import annotations

import time
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from .sequences import PreparedDataset


def run_statistical_baselines(prepared: PreparedDataset) -> Dict[str, Dict]:
    """
    Runs deterministic statistical baselines:
    1. Historical Average (Train mean by hour-of-week)
    2. Persistence (y_{t-1})
    3. Seasonal Naive 24h (y_{t-24})
    4. Seasonal Naive 168h (y_{t-168})
    """
    results: Dict[str, Dict] = {}

    # 1. Historical Average (Hour-of-Week profile fitted strictly on Train)
    t0 = time.perf_counter()
    tr_ts = pd.DatetimeIndex(prepared.timestamps["train"])
    tr_df = pd.DataFrame(
        {"dow": tr_ts.day_of_week, "hour": tr_ts.hour, "y": prepared.y_raw["train"]}
    )
    how_profile = tr_df.groupby(["dow", "hour"])["y"].mean().to_dict()
    global_mean = float(np.mean(prepared.y_raw["train"]))
    train_time = time.perf_counter() - t0

    def _predict_how(ts_arr: np.ndarray) -> np.ndarray:
        idx = pd.DatetimeIndex(ts_arr)
        return np.array(
            [how_profile.get((int(d), int(h)), global_mean) for d, h in zip(idx.day_of_week, idx.hour)],
            dtype=np.float64,
        )

    t1 = time.perf_counter()
    val_pred_how = _predict_how(prepared.timestamps["val"])
    test_pred_how = _predict_how(prepared.timestamps["test"])
    infer_time = time.perf_counter() - t1

    results["historical_avg"] = {
        "val_pred": val_pred_how,
        "test_pred": test_pred_how,
        "train_time_sec": round(train_time, 4),
        "infer_time_sec": round(infer_time, 4),
        "param_count": int(len(how_profile)),
    }

    # 2-4. Lag-based naive baselines extracted from raw unscaled tabular lags
    tab_cols = prepared.tab_feature_names
    for key, col_name in [
        ("persistence", "flow_lag_1h"),
        ("seasonal_naive_24", "flow_lag_24h"),
        ("seasonal_naive_168", "flow_lag_168h"),
    ]:
        if col_name not in tab_cols:
            continue
        col_idx = tab_cols.index(col_name)
        mean_i = float(prepared.scalers.scaler_tab.mean_[col_idx])
        scale_i = float(prepared.scalers.scaler_tab.scale_[col_idx])

        t0 = time.perf_counter()
        val_pred = prepared.X_tab["val"][:, col_idx] * scale_i + mean_i
        test_pred = prepared.X_tab["test"][:, col_idx] * scale_i + mean_i
        infer_t = time.perf_counter() - t0

        results[key] = {
            "val_pred": val_pred.astype(np.float64),
            "test_pred": test_pred.astype(np.float64),
            "train_time_sec": 0.0,
            "infer_time_sec": round(infer_t, 5),
            "param_count": 0,
        }

    return results


def train_random_forest_baseline(
    prepared: PreparedDataset,
    seed: int = 42,
    n_estimators: int = 250,
    max_depth: int = 20,
    min_samples_leaf: int = 3,
) -> Dict:
    """Train Random Forest Regressor on causal tabular features (original target scale)."""
    t0 = time.perf_counter()
    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=0.7,
        n_jobs=-1,
        random_state=seed,
    )
    rf.fit(prepared.X_tab["train"], prepared.y_raw["train"])
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    val_pred = rf.predict(prepared.X_tab["val"]).astype(np.float64)
    test_pred = rf.predict(prepared.X_tab["test"]).astype(np.float64)
    infer_time = time.perf_counter() - t1

    total_nodes = int(sum(est.tree_.node_count for est in rf.estimators_))
    return {
        "model": rf,
        "val_pred": val_pred,
        "test_pred": test_pred,
        "train_time_sec": round(train_time, 3),
        "infer_time_sec": round(infer_time, 4),
        "param_count": total_nodes,
        "hyperparams": {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "max_features": 0.7,
        },
    }


def train_xgboost_baseline(
    prepared: PreparedDataset,
    seed: int = 42,
    n_estimators: int = 1200,
    learning_rate: float = 0.04,
    max_depth: int = 6,
    subsample: float = 0.85,
    colsample_bytree: float = 0.8,
) -> Dict:
    """
    Train XGBoost Regressor using Validation set strictly for early stopping
    (test set is never seen during training).
    """
    t0 = time.perf_counter()
    xgb = XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_alpha=0.1,
        reg_lambda=1.5,
        early_stopping_rounds=40,
        eval_metric="rmse",
        random_state=seed,
        n_jobs=-1,
    )
    xgb.fit(
        prepared.X_tab["train"],
        prepared.y_raw["train"],
        eval_set=[(prepared.X_tab["val"], prepared.y_raw["val"])],
        verbose=False,
    )
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    val_pred = xgb.predict(prepared.X_tab["val"]).astype(np.float64)
    test_pred = xgb.predict(prepared.X_tab["test"]).astype(np.float64)
    infer_time = time.perf_counter() - t1

    best_iter = int(getattr(xgb, "best_iteration", n_estimators - 1)) + 1
    return {
        "model": xgb,
        "val_pred": val_pred,
        "test_pred": test_pred,
        "train_time_sec": round(train_time, 3),
        "infer_time_sec": round(infer_time, 4),
        "param_count": best_iter * (2 ** max_depth),
        "best_iteration": best_iter,
        "hyperparams": {
            "n_estimators": n_estimators,
            "best_iteration": best_iter,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
        },
    }
