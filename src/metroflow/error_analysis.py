"""
Detailed regime error analysis across peak hours, weekends, holidays, weather conditions,
and demand quartiles on the identical chronological Test set.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .metrics import compute_regression_metrics


def compute_regime_error_analysis(
    y_true: np.ndarray,
    predictions_by_model: Dict[str, np.ndarray],
    test_context_df: pd.DataFrame,
) -> Dict:
    """
    Computes RMSE, MAE, WAPE, and bias across operational and environmental regimes
    using the exact aligned test predictions and metadata.
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    ctx = test_context_df.reset_index(drop=True)
    if len(ctx) != len(yt):
        raise ValueError(f"Context length {len(ctx)} != y_true length {len(yt)}")

    q25 = float(np.quantile(yt, 0.25))
    q75 = float(np.quantile(yt, 0.75))

    is_morning_peak = ctx["is_morning_peak"].to_numpy() > 0.5
    is_evening_peak = ctx["is_evening_peak"].to_numpy() > 0.5
    is_peak = is_morning_peak | is_evening_peak
    is_night = ctx["is_night_low"].to_numpy() > 0.5
    is_off_peak = (~is_peak) & (~is_night)
    is_weekend = ctx["is_weekend"].to_numpy() > 0.5
    is_holiday = ctx["is_holiday_flag"].to_numpy() > 0.5
    weather_raw = ctx["weather_type"].fillna("Unknown").astype(str)

    regimes: Dict[str, np.ndarray] = {
        "All Test Samples": np.ones(len(yt), dtype=bool),
        "Morning Peak (07-09h Weekday)": is_morning_peak,
        "Evening Peak (16-18h Weekday)": is_evening_peak,
        "All Peak Hours": is_peak,
        "Daytime Off-Peak": is_off_peak,
        "Late Night (00-04h)": is_night,
        "Weekdays": ~is_weekend,
        "Weekends": is_weekend,
        "Holidays": is_holiday,
        "Non-Holidays": ~is_holiday,
        "Weather: Clear": weather_raw == "Clear",
        "Weather: Clouds": weather_raw == "Clouds",
        "Weather: Rain/Drizzle/Storm": weather_raw.isin(["Rain", "Drizzle", "Thunderstorm"]),
        "Weather: Snow/Mist/Fog/Haze": weather_raw.isin(["Snow", "Mist", "Fog", "Haze", "Smoke"]),
        f"Low Demand (<= {q25:.0f})": yt <= q25,
        f"Mid Demand ({q25:.0f}-{q75:.0f})": (yt > q25) & (yt <= q75),
        f"High Demand (> {q75:.0f})": yt > q75,
    }

    rows: List[Dict] = []
    hourly_rows: List[Dict] = []

    for model_key, yp_arr in predictions_by_model.items():
        yp = np.asarray(yp_arr, dtype=np.float64).ravel()
        for regime_name, mask in regimes.items():
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            m = compute_regression_metrics(yt[mask], yp[mask])
            bias = float(np.mean(yp[mask] - yt[mask]))
            rows.append(
                {
                    "model_key": model_key,
                    "regime": regime_name,
                    "sample_count": cnt,
                    "rmse": m["rmse"],
                    "mae": m["mae"],
                    "wape": m["wape"],
                    "r2": m["r2"],
                    "mean_bias": round(bias, 2),
                }
            )

        # Hour-of-day error breakdown (0..23)
        hours = ctx["hour"].to_numpy()
        for h in range(24):
            hmask = hours == h
            if hmask.sum() > 0:
                mh = compute_regression_metrics(yt[hmask], yp[hmask])
                hourly_rows.append(
                    {
                        "model_key": model_key,
                        "hour": h,
                        "sample_count": int(hmask.sum()),
                        "mean_actual": round(float(np.mean(yt[hmask])), 2),
                        "mean_pred": round(float(np.mean(yp[hmask])), 2),
                        "rmse": mh["rmse"],
                        "mae": mh["mae"],
                    }
                )

    return {
        "regime_metrics": rows,
        "hourly_metrics": hourly_rows,
        "demand_quartiles": {"q25": round(q25, 2), "q75": round(q75, 2)},
    }
