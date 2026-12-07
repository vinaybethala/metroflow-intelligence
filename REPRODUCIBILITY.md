# REPRODUCIBILITY.md — MetroFlow Intelligence Reproducibility Protocol

This document specifies the exact software environment, deterministic seed policy, data partitioning, and command sequence required to reproduce every table, figure, model checkpoint, and export in **MetroFlow Intelligence**.

---

## 1. Software & Environment Specification

- **Python:** `3.12.10`
- **Core ML Stack:** `tensorflow 2.22.0`, `keras 3.16.0`, `scikit-learn 1.9.1`, `xgboost 3.4.1`, `numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`, `matplotlib 3.11.2`, `joblib 1.6.0`
- **Web & Testing Stack:** `Django 6.1`, `whitenoise 6.12.0`, `gunicorn >= 22.0.0`, `pytest 9.1.1`
- **Environment Variables:**
  - `TF_ENABLE_ONEDNN_OPTS=0` (prevents oneDNN floating-point summation drift across runs)
  - `KERAS_HOME` set to a writable cache directory when running in restricted environments

Install dependencies via:
```bash
pip install -r requirements.txt
```

---

## 2. Dataset Fingerprint & Canonicalization

- **Input Dataset:** `Dataset/passenger_flow.csv`
- **SHA-256:** `04d150c80677520c693b8fd9c876b3c32bdff41199d2531b61a0b12ab7b8e74a`
- **Raw Records:** `33,750` rows × `15` columns (`2012-10-02 09:00:00` to `2017-05-17 23:00:00`)
- **Canonical Deduplication:** Multiple weather reports sharing identical timestamps (`5,161` duplicate rows) are aggregated into `28,589` unique hourly observations. Redundant column `dew_point` (100% identical to `visibility_in_miles`) is dropped, and `is_holiday` (tagged only at `00:00:00` in raw data) is propagated across the full holiday calendar date.

---

## 3. Leak-Free Split & Feature Protocol

- **Chronological Partitioning (No Shuffling):**
  - **Train (70%):** `20,012` unique hours (`2012-10-02 09:00:00` → `2016-05-20 22:00:00`)
  - **Validation (15%):** `4,288` unique hours (`2016-05-20 23:00:00` → `2016-11-18 08:00:00`)
  - **Test (15%):** `4,289` unique hours (`2016-11-18 09:00:00` → `2017-05-17 23:00:00`)
- **Train-Only Fitting:** `MetroPreprocessor` (invalid `< 150 K` temperature imputation, `rain_p_h` upper capping, `OneHotEncoder` for `weather_type`) and `SplitScalers` (`StandardScaler` on sequence, calendar, weather, tabular, and target arrays) are fitted **strictly on Train**.
- **Aligned Sliding Windows:** All candidate lookbacks (`6, 12, 24, 48` hours) and all 12 benchmarked models are evaluated on identical target timestamps (`17,158` Train, `4,288` Validation, `4,129` Test) with causal `t-1` weather and deterministic target calendar cues.

---

## 4. Random Seeds & Evaluation Definitions

- **Predefined Random Seeds:** `[42, 123, 2026, 7, 100]`
- **Primary Comparison Metric:** Mean Test RMSE in original `Passengers / Hour` units after `scaler_y.inverse_transform`.
- **Zero-Target MAPE Policy:** Exact zero observations (`passenger_flow == 0`, 2 occurrences in raw dataset) are excluded from MAPE (`mape_excluded_zero_count` and `mape_evaluated_count` are logged per model), while WAPE and sMAPE are reported over 100% of samples.

---

## 5. Exact Reproduction Commands

Execute from `OriginDestination/`:

```bash
# 1. Validate dataset & generate dataset_validation.{json,md} and dataset_summary.json
python scripts/validate_dataset.py

# 2. Validation-only lookback selection & bounded hyperparameter tuning
python -u scripts/run_tuning.py

# 3. Full 5-seed multi-model experimental benchmark & error analysis
python -u scripts/run_experiments.py

# 4. Feature & fusion ablation study (Experiments A-E for GRU & LSTM)
python -u scripts/run_ablation.py

# 5. Generate all 15 publication-quality PNG & SVG figures
python scripts/generate_reports.py

# 6. Execute automated unit & integration tests
python -m pytest tests/ -v

# 7. Benchmark web route & lazy inference latency
python scripts/benchmark_app.py
```

---

## 6. Artifact Verification

- **Model Checkpoints:** `models/*.keras` and `models/*.joblib`
- **Preprocessing Artifacts:** `artifacts/preprocessor.joblib`, `artifacts/scalers.joblib`
- **Experiment Outputs:** `experiments/research_results.json`, `experiments/research_results.csv`, `experiments/per_seed_results.csv`, `experiments/predictions.csv`, `experiments/ablation_results.csv`, `experiments/tuning_results.csv`, `experiments/experiment_metadata.json`
- **Cache Integrity Check:** `metroflow.artifacts.is_cache_valid()` verifies dataset SHA-256 against `experiment_metadata.json` on every dashboard load.
