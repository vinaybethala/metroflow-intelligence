# PROJECT_AUDIT.md — MetroFlow Intelligence Forensic & Engineering Audit

**Audit Date:** 2026-12-07  
**Repository:** `OriginDestination/` (Git branch `backup/original-implementation` preserves the pre-audit state at commit `37ae546`)  
**Dataset Inspected:** `Dataset/passenger_flow.csv` (SHA-256: `04d150c80677520c693b8fd9c876b3c32bdff41199d2531b61a0b12ab7b8e74a`)

---

## 1. Existing Architecture Overview

The existing application is a Django 2.1.7 web application backed by Python 3.7, TensorFlow 1.14.0, Keras 2.3.1, Scikit-Learn 0.22.2.post1, Pandas 0.25.3, Matplotlib 3.1.1, and SQLite3 (`db.sqlite3`):

- **Entry & Routing:** `Metro/settings.py`, `Metro/urls.py`, `Metro/wsgi.py`, `MetroApp/urls.py`.
- **Monolithic Controller & ML Pipeline:** `MetroApp/views.py` (922 lines) combines TensorFlow 1.x session/graph setup, CSV loading, preprocessing, model construction, training/weight loading, metric computation, Matplotlib base64 plotting, authentication, and HTML rendering.
- **Offline Prototype Script:** `test.py` (127 lines) is the original training/prototyping script that produced `model/affn_weights.hdf5` and `model/extension_weights.hdf5`.
- **Saved Weights:** `model/affn_weights.hdf5` (1.23 MB) and `model/extension_weights.hdf5` (1.64 MB). No saved MLP weights, scalers, encoders, split indices, or experiment metadata exist.
- **Frontend Templates:** `index.html`, `AdminLogin.html`, `base.html`, `AdminScreen.html`, `LoadDataset.html`, `ModelDetail.html`, `ComparisonDashboard.html`, `ViewResult.html`, styled via `MetroApp/static/style.css` (3,094 lines).
- **Deployment:** `Dockerfile` (`python:3.7-slim`, Gunicorn with 2 workers and 180s timeout), `requirements.txt`, `run.bat`.

---

## 2. Actual Implemented Functionality vs. Claimed Functionality

| Claimed Component | Actual Implementation Observed | Assessment |
| :--- | :--- | :--- |
| **Origin-Destination (OD) Station Graph Forecasting** | `Dataset/passenger_flow.csv` has **33,750 rows and 15 columns** (`date_time`, `is_holiday`, `air_pollution_index`, `humidity`, `wind_speed`, `wind_direction`, `visibility_in_miles`, `dew_point`, `temperature`, `rain_p_h`, `snow_p_h`, `clouds_all`, `weather_type`, `weather_description`, `passenger_flow`). There are **zero** origin station IDs, destination station IDs, adjacency matrices, or OD trip pairs. | **Unsupported claim.** The dataset supports *aggregate hourly passenger-flow forecasting*, not station-level OD matrix forecasting. |
| **2D Enhanced Multi-Graph Convolution (EMGC)** | `views.py:217,431-434,466-469` and `test.py:45,83-86,103-106` reshape a 12-feature tabular vector into `(N, 12, 1, 1)` and apply `Conv2D(32, (1, 1))` + `MaxPooling2D((1, 1))` twice. | **Not a graph convolution.** `1x1` Conv2D over a `(12, 1, 1)` tensor applies pointwise channel projections independently to each feature without any adjacency matrix or neighborhood aggregation; `MaxPooling2D((1, 1))` is a mathematical identity operation. |
| **Temporal Sequence Learning (Bi-GRU / LSTM)** | `views.py:436-437,471-472` apply `Flatten()` then `RepeatVector(2)`, creating a synthetic sequence of length 2 by duplicating the same single-timestamp feature vector twice before `Bidirectional(GRU(32))` or `LSTM(64)`. | **Not genuine temporal modeling.** The recurrent layer receives zero historical timesteps; it processes a duplicated single-row snapshot. |
| **Adaptive Attention-Based Feature Fusion** | `views.py:438,473` apply a single `Dense(256, activation='relu')` layer after the recurrent layer. No multi-branch encoders, gating, or attention weights exist. | **Not implemented.** |
| **80/20 Holdout on 33,750 Records** | `views.py:184` and `test.py:22` slice `full_df.head(5000)` / `nrows=5000`, then split 80/20 to yield 4,000 train and 1,000 test samples. | **Inconsistent & incomplete.** Only 14.8% of the dataset (first ~7 months of ~4.6 years) is used. |
| **Energy Consumption Remnants** | `test.py:73-77` labels plots `'True Energy Consumption'` / `'Predicted Energy Consumption'` and names models `'Extension CNN2D'`. | Confirms the ML code was adapted from a generic single-step tabular template. |

---

## 3. Forensic Audit of Hardcoded, Swapped, and Unverified Values

Running the untouched existing pipeline in Python 3.7 (`views.evaluate_mlp`, `views.evaluate_affn_gru`, `views.evaluate_affn_lstm`) produced:

- **Existing MLP** (`MLPRegressor(max_iter=100, random_state=42)` on 1,000 random test rows from first 5,000):
  - `rmse` (MinMax-scaled): `0.2752` | `mape` (MinMax-scaled, unmultiplied): `2.5267` | `mae`: `0.2385`
  - `rmse_unscaled`: `1943.82` | `mae_unscaled`: `1684.94` | `mape_unscaled_pct`: `172.54%`
- **Existing AFFN-GRU** (loaded `model/affn_weights.hdf5`):
  - `rmse`: `0.2526` | `mape`: `2.3151` | `mae`: `0.2118`
  - `rmse_unscaled`: `1784.68` | `mae_unscaled`: `1495.86` | `mape_unscaled_pct`: `157.19%`
- **Existing AFFN-LSTM** (loaded `model/extension_weights.hdf5`):
  - `rmse`: `0.2498` | `mape`: `2.1876` | `mae`: `0.2094`
  - `rmse_unscaled`: `1764.94` | `mae_unscaled`: `1479.20` | `mape_unscaled_pct`: `149.15%`

### Hardcoded / Inconsistent Values Found in Repository

| Location | Hardcoded / Misrepresented Item | Finding |
| :--- | :--- | :--- |
| `MetroApp/templates/index.html:106,507,539,571` | `0.2752` (MLP), `0.2498 (Best Performance)` assigned to **AFFN-GRU**, `0.2858` assigned to **AFFN-LSTM** | **Manually altered/swapped.** `0.2498` was actually LSTM's leaky normalized RMSE in `views.py`, while `0.2858` does not match any output from the saved weights (`0.2526` for GRU). |
| `README.md:31-33` | `0.2752 / 0.2318` (MLP), `0.2498 / 0.2012` (AFFN-GRU, marked Top Accuracy), `0.2858 / 0.2415` (AFFN-LSTM) | **Hardcoded & fabricated MAPE values.** `0.2318`, `0.2012`, `0.2415` do not match `safe_calculate_metrics` output (`2.5267`, `2.3151`, `2.1876`). |
| `MetroApp/templates/AdminScreen.html:58,77,96,115-116,225,264,301` | `~0.2752` (MLP), `~0.2526` (GRU), `~0.2498` (LSTM), `RMSE ~0.2498 vs. MLP Baseline ~0.2752`, `1,000` holdout | Hardcoded preview values in dashboard cards; contradicts `index.html` and `ComparisonDashboard.html`. |
| `MetroApp/templates/ComparisonDashboard.html:76-80,92,110,185-186,353` | Hardcodes `"AFFN (EMGC-GRU)"` as Best Performing Model, displays `{{ gru_rmse }}` in "Minimum Test RMSE" card, `+{{ gru_rmse_gain }}%` in "Relative Gain", and `"AFFN Preserved"` on every sample row. | Ignores actual winner when LSTM (`0.2498`) < GRU (`0.2526`); hardcodes superiority. |
| `MetroApp/templates/base.html:190`, `ModelDetail.html:125-126`, `ComparisonDashboard.html:43`, `views.py:848,858,868` | `"Verified Pipeline"`, `"No Data Leakage"`, `"Verified Holdout"`, `"Evaluated & Verified"`, `"Published Reference Architecture"` | **Unsupported status claims** given confirmed data leakage and missing validation checks. |

---

## 4. Data Leakage & Experimental Protocol Flaws

1. **Test-Set Leakage During Training (`test.py:96,116` & `views.py:446,481`):** `model.fit(..., validation_data=(X_test, y_test))` directly used the test partition to checkpoint `affn_weights.hdf5` and `extension_weights.hdf5` via `ModelCheckpoint(..., save_best_only=True)`.
2. **Global Preprocessing Leakage (`views.py:203-214`, `test.py:33-43`):** `LabelEncoder` and `MinMaxScaler` (`scaler_X`, `scaler_y`) were fitted on all 5,000 rows *before* splitting into train and test.
3. **Random Shuffling of Time Series (`views.py:220`, `test.py:47`):** `train_test_split(..., test_size=0.2, random_state=42)` shuffles observations across time, allowing future hours (e.g., `t+1`) to appear in `X_train` while predicting `t`.
4. **Destruction of Temporal Signals (`views.py:195`, `test.py:24`):** `date_time` and `is_holiday` were dropped completely! Without hour-of-day, day-of-week, or historical flow lags, the models could not observe metro rush hours, leading to unscaled RMSEs of `1,765–1,944` passengers/hour on a series with `std = 1,991.5`.
5. **Dataset Integrity Issues Unhandled:**
   - **5,161 duplicate `date_time` entries** (8,799 total rows sharing timestamps with identical `passenger_flow` and `temperature` when multiple weather descriptions were logged in the same hour; `air_pollution_index` differs across 3,633 of those duplicate timestamps).
   - **Exact duplicate feature column:** `visibility_in_miles == dew_point` for all 33,750 rows (`100%` identical).
   - **Sensor outliers:** 10 rows in Jan–Feb 2014 have `temperature = 0.0` Kelvin; 1 row (`2016-07-11 17:00:00`) has `rain_p_h = 9831.3`.
   - **Zero targets:** 2 rows (`2016-07-23 18:00:00` and `23:00:00`) have `passenger_flow = 0`.
   - **Irregular hourly gaps:** While median step is 1 hour (26,024 transitions), there are 2,173 2-hour gaps and larger gaps up to multiple days.
6. **Flawed Metric Reporting (`views.py:109-125`):**
   - Primary dashboard `mape` (`2.5267`, `2.3151`, `2.1876`) was calculated on MinMax-normalized `[0, 1]` targets (where near-zero targets cause division by `eps = 1e-4`), without multiplying by 100.
   - True unscaled `mape_unscaled_pct` was `172.54%`, `157.19%`, `149.15%`, omitted from comparison tables.
   - Missing `R²`, `sMAPE`, `WAPE`, `MSE`, and zero-target policy documentation.
7. **Unfair / Incomplete Benchmarking:**
   - `MLPRegressor(max_iter=100)` stopped prematurely without tuning or historical features.
   - No statistical baselines (Historical Average, Persistence/Seasonal Naive), no tree baselines (Random Forest, XGBoost), no multi-seed runs, no validation split, no hyperparameter search, and no ablation study.

---

## 5. Performance Bottlenecks

1. **TensorFlow Eager Import at Web Server Startup (`views.py:41-43`):** Importing `MetroApp.views` initializes TensorFlow and creates a TF session synchronously before serving any page, including the public homepage.
2. **Repeated CSV Parsing & Preprocessing on Page Loads (`views.py:509,554,579`):** `index`, `AdminScreen`, and `LoadDataset` all call `load_and_preprocess_dataset()`.
3. **Training Inside HTTP Request Handlers (`views.py:406-420, 645, 798`):** `TrainMLP` re-fits `MLPRegressor` on every GET request; `Graphs` forces evaluation and Matplotlib rendering on-demand.
4. **No Persistent Artifact Caching:** Models, scalers, predictions, metrics, and charts are held only in process-local `PIPELINE_STATE` memory, lost on worker restart or across Gunicorn workers.
5. **Obsolete Runtime Stack:** Python 3.7 + TensorFlow 1.14 + Django 2.1.7 lacks Keras `.keras` serialization, security updates, and modern CPU vectorization.

---

## 6. Proposed Remediation Plan

1. **Modernize Stack & Modular Structure:** Separate ML research code into `src/metroflow/` (`data.py`, `preprocessing.py`, `features.py`, `sequences.py`, `metrics.py`, `models.py`, `baselines.py`, `tuning.py`, `experiments.py`, `ablation.py`, `error_analysis.py`, `visualization.py`, `artifacts.py`) and offline CLI runners into `scripts/`. Use Python 3.12 + TensorFlow 2.22 / Keras 3 (`.keras` format) + Scikit-Learn + XGBoost + Statsmodels + Django.
2. **Dataset Cleaning & Deduplication:** Deduplicate hourly timestamps deterministically (aggregating meteorological readings per unique hour), fix/mask invalid `temperature == 0` and extreme `rain_p_h > 500` using training-only statistics, drop the redundant `dew_point` duplicate of `visibility_in_miles` (documented explicitly), and clearly scope the task as **Aggregate Hourly Metro Passenger Flow Forecasting** (explicitly noting the absence of station-level OD matrices in `passenger_flow.csv`).
3. **Leak-Free Chronological Pipeline:** Strict 70% Train / 15% Validation / 15% Test chronological split; fit scalers/encoders on Train only; engineer causal lag (`t-1, t-2, t-3, t-24, t-168`), causal rolling statistics, cyclical calendar features (`sin/cos` hour, day-of-week, month), weekend, rush-hour, and holiday indicators; build genuine sliding windows (`lookback` tuned on Validation across `{6, 12, 24, 48}`).
4. **Honest Architectures & Learnable Feature Fusion:** Implement fair, validation-tuned MLP, Standard GRU, Standard LSTM, and **Adaptive Feature Fusion Network (AFFN)** with separate modality encoders (historical flow sequence, temporal/calendar features, weather/environmental features) combined via learnable gating/attention fusion (distinct from multi-graph EMGC, which is documented as inapplicable to non-graph single-series data).
5. **Strong Baselines, 5-Seed Evaluation & Ablation:** Evaluate Historical Average, Persistence, Seasonal Naive (24h & 168h), SARIMAX (if tractable), Random Forest, XGBoost, Tuned MLP, Standard GRU, Standard LSTM, AFFN-GRU, and AFFN-LSTM across 5 seeds (`42, 123, 2026, 7, 100`) with paired block-bootstrap confidence intervals, dynamic best-model selection on mean test RMSE, feature/fusion ablation (Experiments A–E), and regime error analysis.
6. **Train-Once, Load-Many Web Architecture:** Pre-generate verified `.keras` / `.joblib` models, JSON/CSV metrics, predictions, and publication-grade PNG/SVG charts into `artifacts/`, `models/`, `experiments/`, and `reports/`. Serve cached artifacts in <1s without importing TensorFlow during ordinary navigation, and support controlled background re-evaluation/training jobs.
7. **Full Testing & Research Documentation:** Automated pytest suite covering preprocessing, leakage, splits, metrics, artifacts, APIs, and UI consistency, plus `EXPERIMENT_REPORT.md`, `REVIEWER_RESPONSE.md`, `PERFORMANCE_REPORT.md`, `REPRODUCIBILITY.md`, and updated `README.md`.
