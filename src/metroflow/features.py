"""
Causal temporal, lag, rolling, and meteorological feature engineering on an hourly grid.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

from .config import MAX_FFILL_GAP_HOURS
from .preprocessing import MetroPreprocessor


CALENDAR_FEATURE_COLS = [
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "doy_sin",
    "doy_cos",
    "is_weekend",
    "is_morning_peak",
    "is_evening_peak",
    "is_night_low",
    "is_holiday_flag",
]

STEP_CALENDAR_COLS = [
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "is_holiday_flag",
]


def add_calendar_features(index_dt: pd.DatetimeIndex, holiday_flags: pd.Series) -> pd.DataFrame:
    """Compute deterministic calendar and cyclical time features for any timestamp."""
    hour = index_dt.hour.to_numpy(dtype=np.float64)
    dow = index_dt.day_of_week.to_numpy(dtype=np.float64)
    month = index_dt.month.to_numpy(dtype=np.float64)
    doy = index_dt.day_of_year.to_numpy(dtype=np.float64)

    is_weekend = (dow >= 5).astype(np.float64)
    is_weekday = 1.0 - is_weekend
    is_morning_peak = (((hour >= 7) & (hour <= 9)) & (is_weekday > 0.5)).astype(np.float64)
    is_evening_peak = (((hour >= 16) & (hour <= 18)) & (is_weekday > 0.5)).astype(np.float64)
    is_night_low = ((hour >= 0) & (hour <= 4)).astype(np.float64)

    return pd.DataFrame(
        {
            "hour_sin": np.sin(2.0 * np.pi * hour / 24.0),
            "hour_cos": np.cos(2.0 * np.pi * hour / 24.0),
            "dow_sin": np.sin(2.0 * np.pi * dow / 7.0),
            "dow_cos": np.cos(2.0 * np.pi * dow / 7.0),
            "month_sin": np.sin(2.0 * np.pi * (month - 1.0) / 12.0),
            "month_cos": np.cos(2.0 * np.pi * (month - 1.0) / 12.0),
            "doy_sin": np.sin(2.0 * np.pi * (doy - 1.0) / 365.25),
            "doy_cos": np.cos(2.0 * np.pi * (doy - 1.0) / 365.25),
            "is_weekend": is_weekend,
            "is_morning_peak": is_morning_peak,
            "is_evening_peak": is_evening_peak,
            "is_night_low": is_night_low,
            "is_holiday_flag": holiday_flags.to_numpy(dtype=np.float64),
        },
        index=index_dt,
    )


def build_hourly_feature_grid(
    canonical_df: pd.DataFrame,
    preprocessor: MetroPreprocessor,
    max_ffill_gap_hours: int = MAX_FFILL_GAP_HOURS,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Transform canonical chronological observations using a Train-fitted preprocessor,
    reindex onto a continuous 1-hour grid, and compute strictly causal historical features.

    IMPORTANT:
    - `y_raw` preserves NaN on unobserved hours; targets are NEVER imputed.
    - `flow_input` and weather inputs use short causal forward-fill (`limit=max_ffill_gap_hours`)
      exclusively for historical input windows, paired with `is_flow_observed`.
    """
    transformed = preprocessor.transform(canonical_df)
    transformed = transformed.set_index("date_time").sort_index()

    full_index = pd.date_range(transformed.index.min(), transformed.index.max(), freq="1h")
    grid = transformed.reindex(full_index)

    # Target: strictly un-imputed observed passenger flow
    grid["y_raw"] = grid["passenger_flow"].astype(np.float64)
    grid["is_observed"] = grid["y_raw"].notna().astype(np.float64)

    # Propagate holiday flag at date level for all 24h grid slots
    if "is_holiday_flag" in grid.columns:
        holiday_dates = set(transformed.index[transformed["is_holiday_flag"] > 0].date)
        grid["is_holiday_flag"] = pd.Series(full_index.date, index=full_index).isin(holiday_dates).astype(np.float64)
    else:
        grid["is_holiday_flag"] = 0.0

    # Add deterministic calendar features across the full grid
    cal_df = add_calendar_features(full_index, grid["is_holiday_flag"])
    for col in cal_df.columns:
        grid[col] = cal_df[col]

    # Causal forward-fill for historical input series only (strictly limited)
    grid["flow_input"] = grid["y_raw"].ffill(limit=max_ffill_gap_hours)
    grid["flow_diff_1h"] = grid["flow_input"] - grid["flow_input"].shift(1)
    grid["flow_diff_24h"] = grid["flow_input"] - grid["flow_input"].shift(24)
    grid["flow_lag_168h_ctx"] = grid["flow_input"].shift(168)

    base_weather_cols = [
        "air_pollution_index",
        "humidity",
        "wind_speed",
        "wind_dir_sin",
        "wind_dir_cos",
        "visibility_in_miles",
        "temperature",
        "rain_p_h",
        "snow_p_h",
        "clouds_all",
    ] + list(preprocessor.weather_categories_)

    for col in base_weather_cols:
        if col in grid.columns:
            grid[col] = grid[col].astype(np.float64).ffill(limit=max_ffill_gap_hours)

    return grid, base_weather_cols
