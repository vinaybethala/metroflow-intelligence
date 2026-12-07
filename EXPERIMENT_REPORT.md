# EXPERIMENT_REPORT.md — MetroFlow Intelligence Research Findings

**Experiment ID:** `exp_20261207_091533` (`2.0.0-clean`)  
**Dataset:** `Dataset/passenger_flow.csv` (SHA-256: `04d150c80677520c693b8fd9c876b3c32bdff41199d2531b61a0b12ab7b8e74a`)  
**Random Seeds:** `[42, 123, 2026, 7, 100]` (5 runs per model in main benchmark; 2 runs `[42, 123]` in ablation)  
**Primary Metric:** Mean Test RMSE in original `Passengers / Hour` units

---

## 1. Research Objective & Scope Clarification

This experimental investigation evaluates regression and sequence deep learning architectures for **1-hour-ahead aggregate hourly metro passenger-flow forecasting** (`passenger_flow`, range `0–7,280`, mean `3,240.12`, std `1,991.49`).

Programmatic validation of `Dataset/passenger_flow.csv` confirmed **33,750 raw rows** and **15 columns** with **zero** origin station IDs, destination station IDs, or inter-station adjacency matrices. Accordingly, genuine station-level Origin-Destination matrix forecasting cannot be claimed on this dataset, and no fabricated graph convolutions (EMGC) are used. Instead, the proposed AFFN models implement **learnable modality-attention and feature-wise gated fusion (`AdaptiveModalityFusion`)** across three genuine input modalities: (1) causal passenger-flow sequences, (2) deterministic target calendar/holiday features, and (3) past (`t-1`) meteorological/air-quality observations.

---

## 2. Dataset & Leak-Free Experimental Protocol

- **Deduplication & Cleaning:** `5,161` duplicate-timestamp weather rows were aggregated into `28,589` unique hourly timestamps (`2012-10-02 09:00:00` → `2017-05-17 23:00:00`). Identical redundant column `dew_point` (`== visibility_in_miles` for all rows) was dropped. `is_holiday` (tagged only at `00:00:00` in raw data) was propagated across entire holiday calendar dates.
- **Chronological 70 / 15 / 15 Split:**
  - **Train:** `20,012` unique hours (`2012-10-02 09:00` → `2016-05-20 22:00`) → `15,269` aligned valid windows
  - **Validation:** `4,288` unique hours (`2016-05-20 23:00` → `2016-11-18 08:00`) → `4,288` aligned valid windows
  - **Test:** `4,289` unique hours (`2016-11-18 09:00` → `2017-05-17 23:00`) → `3,962` aligned valid windows
- **Train-Only Fitting:** `MetroPreprocessor` (imputation of 10 invalid `0.0 K` temperatures, capping of `rain_p_h` at Train max `55.63 mm/h` to sanitize the `9831.3 mm/h` sensor spike in Validation, one-hot `weather_type` encoding) and `SplitScalers` (`StandardScaler`) were fitted **strictly on Train**.
- **Lookback Selection (`L = 24h`):** Validation-only evaluation across `{6, 12, 24, 48}` hours (prior to `flow_lag_168h_ctx` sequence addition) yielded mean Validation RMSEs of `366.26` (`6h`), `370.29` (`12h`), **`365.20` (`24h`)**, and `371.23` (`48h`); `L = 24h` was selected.
- **Zero-Target MAPE Policy:** Exact zero targets (`passenger_flow == 0`, 0 occurrences in Test; 2 occurrences in raw dataset) are excluded from MAPE; WAPE and sMAPE are reported over 100% of samples.

---

## 3. Main 5-Seed Experimental Results (`n = 3,962` Test Samples)

| Rank | Model | Runs | Test RMSE (Mean ± Std) | Test MAE (Mean ± Std) | MAPE (%) | WAPE (%) | sMAPE (%) | R² | Train Time (s) | Params |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **XGBoost Regressor** | 5 | **255.24 ± 1.02** | **165.65 ± 1.01** | **7.63%** | **5.08%** | **7.55%** | **0.9831** | 10.50 | 14,080 |
| 2 | **Existing MLP (Tuned Baseline)** | 5 | **308.17 ± 3.38** | **211.88 ± 2.85** | **10.23%** | **6.49%** | **10.20%** | **0.9754** | 12.34 | 35,107 |
| 3 | **Standard GRU (Concatenation)** | 5 | 326.68 ± 8.69 | 235.59 ± 8.20 | 12.48% | 7.22% | 12.14% | 0.9723 | 40.75 | 25,601 |
| 4 | **Proposed AFFN-GRU (Attention Fusion)** | 5 | 330.62 ± 4.04 | 229.73 ± 3.73 | 10.80% | 7.04% | 10.68% | 0.9717 | 70.06 | 56,546 |
| 5 | **Extended AFFN-LSTM (Attention Fusion)** | 5 | 360.17 ± 19.16 | 249.48 ± 15.29 | 11.61% | 7.65% | 11.57% | 0.9663 | 96.08 | 63,586 |
| 6 | **Standard LSTM (Concatenation)** | 5 | 363.19 ± 15.05 | 262.48 ± 13.60 | 13.89% | 8.04% | 13.56% | 0.9657 | 41.09 | 31,617 |
| 7 | Historical Average (Hour-of-Week) | 1 | 497.84 | 308.48 | 12.49% | 9.45% | 11.59% | 0.9357 | 0.01 | 168 |
| 8 | Seasonal Naive (168h) | 1 | 587.53 | 334.98 | 14.24% | 10.27% | 13.53% | 0.9105 | 0.00 | 0 |
| 9 | Persistence (t-1h) | 1 | 824.15 | 585.47 | 26.71% | 17.94% | 25.93% | 0.8239 | 0.00 | 0 |
| 10 | Seasonal Naive (24h) | 1 | 1037.89 | 585.85 | 26.78% | 17.96% | 22.69% | 0.7207 | 0.00 | 0 |

### Paired 24-Hour Moving-Block Bootstrap Tests (5-Seed Ensembles, 1,000 Resamples)

- **XGBoost vs. AFFN-GRU:** ΔRMSE = `-48.35` Pass/hr (95% CI `[-59.43, -36.72]`, `p = 0.000`) → XGBoost is significantly better.
- **AFFN-GRU vs. Existing MLP:** ΔRMSE = `+2.37` Pass/hr (95% CI `[-5.19, +12.64]`, `p = 0.488`) → 5-seed ensemble difference is not statistically significant.
- **AFFN-GRU vs. AFFN-LSTM:** ΔRMSE = `-22.98` Pass/hr (95% CI `[-29.70, -17.58]`, `p = 0.000`) → AFFN-GRU significantly outperforms AFFN-LSTM under identical conditions.
- **AFFN-GRU vs. Standard GRU:** ΔRMSE = `-1.52` Pass/hr (95% CI `[-8.05, +5.56]`, `p = 0.592`); AFFN-GRU lowers mean MAE (`229.73` vs `235.59`) and halves cross-seed RMSE std (`4.04` vs `8.69`).

---

## 4. Ablation Study Findings (2 Seeds `[42, 123]`)

| Backbone | Exp | Configuration | Test RMSE (Mean ± Std) | Gain vs. Exp A | Params |
|:---|:---|:---|---:|---:|---:|
| GRU | Exp A | Historical Flow Only | 296.55 ± 0.93 | 0.00% | 21,505 |
| GRU | Exp B | **Flow + Temporal/Calendar (No Weather)** | **283.49 ± 5.29** | **+4.40%** | 24,001 |
| GRU | Exp C | Flow + Weather (No Calendar) | 373.99 ± 9.33 | -26.11% | 24,769 |
| GRU | Exp D | Flow + Temporal + Weather (Concat) | 331.35 ± 9.19 | -11.73% | 25,601 |
| GRU | Exp E | Flow + Temporal + Weather (AFFN Fusion) | 335.60 ± 3.42 | -13.17% | 56,546 |
| LSTM | Exp A | Historical Flow Only | 293.46 ± 6.74 | 0.00% | 26,625 |
| LSTM | Exp B | **Flow + Temporal/Calendar (No Weather)** | **277.48 ± 1.30** | **+5.45%** | 30,017 |
| LSTM | Exp C | Flow + Weather (No Calendar) | 369.89 ± 16.64 | -26.04% | 30,785 |
| LSTM | Exp D | Flow + Temporal + Weather (Concat) | 372.61 ± 0.51 | -26.97% | 31,617 |
| LSTM | Exp E | Flow + Temporal + Weather (AFFN Fusion) | 346.38 ± 7.11 | -18.03% | 63,586 |

### Key Scientific Takeaways

1. **Tuned MLP & XGBoost excel on engineered causal tabular features:** With proper `lag_1..lag_24`, `lag_168`, causal rolling statistics, and holiday/calendar encodings, XGBoost (`255.24`) and Tuned MLP (`308.17`) outperform the full-feature recurrent models (`326.68–363.19`).
2. **GRU outperforms LSTM on full-feature sequences:** AFFN-GRU (`330.62 ± 4.04`) beats AFFN-LSTM (`360.17 ± 19.16`) by `29.55` Pass/hr with ~4.7× lower seed variance.
3. **Negative Finding on Raw Weather Features:** Including 25-dimensional `t-1` weather/air-pollution features (`Exp C/D/E`) substantially degrades neural sequence generalization (`331–374` RMSE) compared to **Flow + Calendar alone (`Exp B`: `283.49` GRU, `277.48` LSTM)**, where LSTM without weather even outperforms Tuned MLP (`308.17`)! Adaptive Fusion (`Exp E`) partially mitigates this weather overfitting in LSTM (`346.38` vs `372.61` Concat) and stabilizes GRU variance (`3.42` vs `9.19`), but does not fully eliminate the noise introduced by uninformative weather attributes (`air_pollution_index`, sparse `weather_type_*`).

---

## 5. Application Performance Optimization

Measured via `scripts/benchmark_app.py`:
- **Cached Page Load Latency (Warm):** `/` (`13.3 ms`), `/dashboard` (`20.1 ms`), `/TrainMLP` (`37.4 ms`), `/TrainAFFN` (`31.8 ms`), `/TrainLSTM` (`35.7 ms`), `/Graphs` (`30.4 ms`), `/benchmarks` (`25.1 ms`), `/ablation` (`21.7 ms`), `/export` (`33.1 ms`).
- **TensorFlow Decoupling:** `MetroApp/views.py` no longer imports TensorFlow at startup or during ordinary page navigation. Lazy saved-model re-evaluation (`models/affn_gru.keras`, `3,962` samples) runs on-demand in `7.08 s` (`1.19 s` warm single-sample prediction), and background training jobs prevent concurrent duplicates.

---

## 6. Remaining Limitations

1. **No Station-Level OD Matrix:** `passenger_flow.csv` lacks station identifiers and graph topology, limiting empirical claims to aggregate hourly passenger flow.
2. **Ablation Run Budget:** Main benchmark completed all 5 predefined seeds (`[42, 123, 2026, 7, 100]`); ablation completed 2 seeds (`[42, 123]`) due to CPU runtime constraints.
3. **Dataset Time Gaps:** A 7,387-hour gap in 2014–2015 inside the training split and minor 2–10h gaps in Test reduced aligned contiguous windows from `28,589` unique hours to `23,519` (`15,269` Train / `4,288` Val / `3,962` Test).
