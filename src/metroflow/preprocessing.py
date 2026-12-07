"""
Leak-free preprocessing transformations fitted strictly on training data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_WEATHER_COLS = [
    "air_pollution_index",
    "humidity",
    "wind_speed",
    "wind_direction",
    "visibility_in_miles",
    "temperature",
    "rain_p_h",
    "snow_p_h",
    "clouds_all",
]


@dataclass
class MetroPreprocessor:
    """
    Encapsulates anomaly thresholds, missing-value imputers, and categorical encoders
    fitted strictly on the chronological training partition.
    """

    temp_min_valid_k: float = 150.0
    rain_outlier_cutoff: float = 200.0
    train_temp_median_: float = 280.0
    train_rain_cap_: float = 55.63
    numeric_medians_: Dict[str, float] = field(default_factory=dict)
    weather_encoder_: OneHotEncoder = field(default=None, repr=False)
    weather_categories_: List[str] = field(default_factory=list)
    is_fitted_: bool = False

    def fit(self, train_df: pd.DataFrame) -> "MetroPreprocessor":
        """Fit anomaly thresholds, medians, and weather_type encoder on Train only."""
        df = train_df.copy()

        valid_temps = df.loc[df["temperature"] >= self.temp_min_valid_k, "temperature"]
        self.train_temp_median_ = float(valid_temps.median()) if len(valid_temps) > 0 else 280.0

        valid_rain = df.loc[df["rain_p_h"] < self.rain_outlier_cutoff, "rain_p_h"]
        self.train_rain_cap_ = float(valid_rain.max()) if len(valid_rain) > 0 else 60.0

        self.numeric_medians_ = {}
        for col in NUMERIC_WEATHER_COLS:
            if col in df.columns:
                series = df[col].astype(np.float64)
                if col == "temperature":
                    series = series.where(series >= self.temp_min_valid_k, np.nan)
                elif col == "rain_p_h":
                    series = series.clip(lower=0.0, upper=self.train_rain_cap_)
                self.numeric_medians_[col] = float(series.median()) if series.notna().any() else 0.0

        weather_vals = df["weather_type"].fillna("Unknown").astype(str).values.reshape(-1, 1)
        self.weather_encoder_ = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.weather_encoder_.fit(weather_vals)
        self.weather_categories_ = [f"weather_{c}" for c in self.weather_encoder_.categories_[0]]
        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply train-fitted anomaly sanitization, imputation, and encoding."""
        if not self.is_fitted_:
            raise RuntimeError("MetroPreprocessor must be fitted on training data before transform().")

        out = df.copy()
        if "temperature" in out.columns:
            out["temperature"] = out["temperature"].where(
                out["temperature"] >= self.temp_min_valid_k, np.nan
            )
            # Causal forward fill first for brief sensor dropouts, then train median
            out["temperature"] = out["temperature"].ffill().fillna(self.train_temp_median_)

        if "rain_p_h" in out.columns:
            out["rain_p_h"] = out["rain_p_h"].clip(lower=0.0, upper=self.train_rain_cap_)

        for col in NUMERIC_WEATHER_COLS:
            if col in out.columns:
                out[col] = out[col].astype(np.float64).fillna(self.numeric_medians_.get(col, 0.0))

        # Encode wind direction cyclically (0..360 deg)
        if "wind_direction" in out.columns:
            rad = np.deg2rad(out["wind_direction"].values)
            out["wind_dir_sin"] = np.sin(rad)
            out["wind_dir_cos"] = np.cos(rad)

        weather_vals = out["weather_type"].fillna("Unknown").astype(str).values.reshape(-1, 1)
        encoded = self.weather_encoder_.transform(weather_vals)
        for idx, col_name in enumerate(self.weather_categories_):
            out[col_name] = encoded[:, idx]

        return out

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(train_df).transform(train_df)


@dataclass
class SplitScalers:
    """Collection of StandardScalers fitted strictly on training split tensors."""

    scaler_seq: StandardScaler = field(default_factory=StandardScaler)
    scaler_cal: StandardScaler = field(default_factory=StandardScaler)
    scaler_weather: StandardScaler = field(default_factory=StandardScaler)
    scaler_tab: StandardScaler = field(default_factory=StandardScaler)
    scaler_y: StandardScaler = field(default_factory=StandardScaler)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "SplitScalers":
        return joblib.load(path)
