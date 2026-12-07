"""
Aligned sliding-window and multi-branch dataset construction for fair model comparison.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import CANDIDATE_LOOKBACKS, DEFAULT_LOOKBACK
from .features import CALENDAR_FEATURE_COLS, STEP_CALENDAR_COLS, build_hourly_feature_grid
from .preprocessing import MetroPreprocessor, SplitScalers


@dataclass
class PreparedDataset:
    """Container of aligned, leak-free arrays across Train / Val / Test splits."""

    lookback: int
    timestamps: Dict[str, np.ndarray]
    y_raw: Dict[str, np.ndarray]
    y_scaled: Dict[str, np.ndarray]
    X_seq: Dict[str, np.ndarray]
    X_cal: Dict[str, np.ndarray]
    X_weather: Dict[str, np.ndarray]
    X_tab: Dict[str, np.ndarray]
    seq_feature_names: List[str]
    cal_feature_names: List[str]
    weather_feature_names: List[str]
    tab_feature_names: List[str]
    scalers: SplitScalers
    preprocessor: MetroPreprocessor
    split_boundaries: Dict
    raw_test_weather_context: pd.DataFrame


def prepare_aligned_datasets(
    canonical_df: pd.DataFrame,
    split_boundaries: Dict,
    lookback: int = DEFAULT_LOOKBACK,
    max_lookback_for_common_mask: int = max(CANDIDATE_LOOKBACKS),
) -> PreparedDataset:
    """
    Constructs aligned Train/Val/Test tensors using strictly causal past information:
    - Preprocessing & scalers fitted ONLY on Train observations.
    - All lookbacks up to `max_lookback_for_common_mask` (48h) plus `lag_168` are validated
      together so every lookback setting and every model evaluates on IDENTICAL targets.
    """
    train_end_ts = split_boundaries["train_end_ts"]
    val_start_ts = split_boundaries["val_start_ts"]
    test_start_ts = split_boundaries["test_start_ts"]

    train_raw_df = canonical_df[canonical_df["date_time"] <= train_end_ts].copy()
    preprocessor = MetroPreprocessor().fit(train_raw_df)

    grid, base_weather_cols = build_hourly_feature_grid(canonical_df, preprocessor)

    # Sequence per-step features (at step s in [t - lookback, ..., t - 1])
    # Includes flow_lag_168h_ctx and flow_diff_24h so sequence models have identical weekly seasonal parity with MLP
    seq_cols = ["flow_input", "flow_diff_1h", "flow_diff_24h", "flow_lag_168h_ctx", "is_observed"] + STEP_CALENDAR_COLS + base_weather_cols

    # Target-time weather features: strictly from t-1 (latest observed before forecast target t)
    # Plus causal 3h & 24h temperature trends and 3h cumulative rain up to t-1
    weather_t_minus_1 = grid[base_weather_cols].shift(1)
    weather_t_minus_1.columns = [f"{c}_lag1" for c in base_weather_cols]
    weather_extras = pd.DataFrame(
        {
            "temp_diff_3h_lag1": grid["temperature"].shift(1) - grid["temperature"].shift(4),
            "temp_diff_24h_lag1": grid["temperature"].shift(1) - grid["temperature"].shift(25),
            "rain_3h_sum_lag1": grid["rain_p_h"].shift(1).rolling(3, min_periods=1).sum(),
            "humidity_diff_3h_lag1": grid["humidity"].shift(1) - grid["humidity"].shift(4),
        },
        index=grid.index,
    )
    weather_df = pd.concat([weather_t_minus_1, weather_extras], axis=1)
    weather_cols = weather_df.columns.tolist()

    # Causal tabular lags and rolling statistics (all shifted >= 1h so strictly <= t-1)
    tab_dict: Dict[str, pd.Series] = {}
    for lag in range(1, lookback + 1):
        tab_dict[f"flow_lag_{lag}h"] = grid["flow_input"].shift(lag)
    # Long seasonal lag (7 days = 168h) and 24h-ago diff
    tab_dict["flow_lag_168h"] = grid["flow_input"].shift(168)
    tab_dict["flow_diff_1h_lag1"] = grid["flow_input"].shift(1) - grid["flow_input"].shift(2)
    tab_dict["flow_diff_24h_lag1"] = grid["flow_input"].shift(1) - grid["flow_input"].shift(25)

    for win in (3, 6, 12, 24):
        s_shifted = grid["flow_input"].shift(1)
        tab_dict[f"flow_roll_mean_{win}h"] = s_shifted.rolling(win, min_periods=win).mean()
        tab_dict[f"flow_roll_std_{win}h"] = s_shifted.rolling(win, min_periods=win).std().fillna(0.0)
        tab_dict[f"flow_roll_min_{win}h"] = s_shifted.rolling(win, min_periods=win).min()
        tab_dict[f"flow_roll_max_{win}h"] = s_shifted.rolling(win, min_periods=win).max()

    tab_lags_df = pd.DataFrame(tab_dict, index=grid.index)
    cal_df = grid[CALENDAR_FEATURE_COLS].copy()
    tab_full_df = pd.concat([tab_lags_df, cal_df, weather_df], axis=1)
    tab_cols = tab_full_df.columns.tolist()

    # Common validity mask across all candidate lookbacks up to max_lookback_for_common_mask (48h) + lag_168
    flow_shifted = grid["flow_input"].shift(1)
    valid_max_window = flow_shifted.rolling(max_lookback_for_common_mask, min_periods=max_lookback_for_common_mask).count() == max_lookback_for_common_mask
    valid_lag_168 = grid["flow_input"].shift(168).notna()
    valid_weather_hist = grid[base_weather_cols].shift(1).notna().all(axis=1)
    valid_temp_trend = weather_df.notna().all(axis=1)
    valid_target = grid["y_raw"].notna()

    # Ensure every step in [t - max_lookback_for_common_mask, ..., t - 1] has non-null seq features
    seq_step_valid = grid[seq_cols].notna().all(axis=1).astype(np.int32)
    valid_seq_window = seq_step_valid.shift(1).rolling(
        max_lookback_for_common_mask, min_periods=max_lookback_for_common_mask
    ).sum() == max_lookback_for_common_mask

    common_valid = (
        valid_target
        & valid_max_window
        & valid_lag_168
        & valid_weather_hist
        & valid_temp_trend
        & valid_seq_window
    )

    valid_indices = np.where(common_valid.to_numpy())[0]
    grid_ts = grid.index

    # Partition indices strictly by chronological timestamps
    split_idx: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    for idx in valid_indices:
        ts = grid_ts[idx]
        if ts < val_start_ts:
            split_idx["train"].append(idx)
        elif ts < test_start_ts:
            split_idx["val"].append(idx)
        else:
            split_idx["test"].append(idx)

    # Materialize unscaled arrays for each split
    seq_matrix = grid[seq_cols].to_numpy(dtype=np.float32)
    cal_matrix = cal_df.to_numpy(dtype=np.float32)
    weather_matrix = weather_df.to_numpy(dtype=np.float32)
    tab_matrix = tab_full_df.to_numpy(dtype=np.float32)
    y_vector = grid["y_raw"].to_numpy(dtype=np.float64)

    raw_seq, raw_cal, raw_weather, raw_tab, y_raw, timestamps = {}, {}, {}, {}, {}, {}
    for split_name, idx_list in split_idx.items():
        idx_arr = np.asarray(idx_list, dtype=np.int64)
        # Build sliding windows [idx - lookback, ..., idx - 1] vectorized
        offsets = np.arange(-lookback, 0)[None, :] + idx_arr[:, None]
        raw_seq[split_name] = seq_matrix[offsets]  # (N, lookback, D_seq)
        raw_cal[split_name] = cal_matrix[idx_arr]
        raw_weather[split_name] = weather_matrix[idx_arr]
        raw_tab[split_name] = tab_matrix[idx_arr]
        y_raw[split_name] = y_vector[idx_arr]
        timestamps[split_name] = grid_ts[idx_arr].to_numpy()

    # Fit scalers STRICTLY on Train split
    scalers = SplitScalers()
    n_tr, l_tr, d_seq = raw_seq["train"].shape
    scalers.scaler_seq.fit(raw_seq["train"].reshape(n_tr * l_tr, d_seq))
    scalers.scaler_cal.fit(raw_cal["train"])
    scalers.scaler_weather.fit(raw_weather["train"])
    scalers.scaler_tab.fit(raw_tab["train"])
    scalers.scaler_y.fit(y_raw["train"].reshape(-1, 1))

    # Transform all 3 splits with Train-fitted scalers
    X_seq, X_cal, X_weather, X_tab, y_scaled = {}, {}, {}, {}, {}
    for split_name in ("train", "val", "test"):
        n_s = raw_seq[split_name].shape[0]
        X_seq[split_name] = (
            scalers.scaler_seq.transform(raw_seq[split_name].reshape(n_s * lookback, d_seq))
            .reshape(n_s, lookback, d_seq)
            .astype(np.float32)
        )
        X_cal[split_name] = scalers.scaler_cal.transform(raw_cal[split_name]).astype(np.float32)
        X_weather[split_name] = scalers.scaler_weather.transform(raw_weather[split_name]).astype(np.float32)
        X_tab[split_name] = scalers.scaler_tab.transform(raw_tab[split_name]).astype(np.float32)
        y_scaled[split_name] = scalers.scaler_y.transform(y_raw[split_name].reshape(-1, 1)).ravel().astype(np.float32)

    # Preserve raw test context for regime error analysis
    test_idx_arr = np.asarray(split_idx["test"], dtype=np.int64)
    raw_test_context = grid.iloc[test_idx_arr][
        [
            "y_raw",
            "is_weekend",
            "is_morning_peak",
            "is_evening_peak",
            "is_night_low",
            "is_holiday_flag",
            "weather_type",
            "temperature",
            "rain_p_h",
        ]
    ].copy()
    raw_test_context["date_time"] = grid_ts[test_idx_arr]
    raw_test_context["hour"] = grid_ts[test_idx_arr].hour
    raw_test_context["dayofweek"] = grid_ts[test_idx_arr].day_of_week

    return PreparedDataset(
        lookback=lookback,
        timestamps=timestamps,
        y_raw=y_raw,
        y_scaled=y_scaled,
        X_seq=X_seq,
        X_cal=X_cal,
        X_weather=X_weather,
        X_tab=X_tab,
        seq_feature_names=seq_cols,
        cal_feature_names=CALENDAR_FEATURE_COLS,
        weather_feature_names=weather_cols,
        tab_feature_names=tab_cols,
        scalers=scalers,
        preprocessor=preprocessor,
        split_boundaries=split_boundaries,
        raw_test_weather_context=raw_test_context.reset_index(drop=True),
    )
