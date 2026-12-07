# MetroFlow Intelligence 🚇🧠
### Intelligent Adaptive Feature Fusion Network for Metro Passenger Flow Forecasting

[![Live Demo](https://img.shields.io/badge/Live_Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=white)](https://metroflow-intelligence.onrender.com)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Django](https://img.shields.io/badge/Django-6.1-092E20?style=for-the-badge&logo=django&logoColor=white)](https://www.djangoproject.com/)
[![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

A reproducible, leak-free deep learning and statistical benchmarking platform for **1-hour-ahead hourly metro passenger-flow forecasting**, built with Python 3.12, TensorFlow 2 / Keras 3 (`.keras`), Scikit-Learn, XGBoost, and Django.

---

## 📌 Scope & Dataset Clarification

Programmatic validation of `Dataset/passenger_flow.csv` (`33,750` raw rows → `28,589` unique hourly timestamps from `2012-10-02` to `2017-05-17`) confirms that the dataset provides **aggregate hourly passenger-flow and meteorological records** without station identifiers or Origin-Destination adjacency matrices. Accordingly:
- The forecasting pipeline models **aggregate hourly metro demand** using strict chronological splits (**70% Train / 15% Validation / 15% Test** -> `15,269` / `4,288` / `3,962` aligned `24h` causal windows).
- The AFFN models implement **learnable modality-attention and feature-wise gating (`AdaptiveModalityFusion`)** across causal flow sequences, target calendar/holiday features, and past (`t-1`) weather features—rather than fabricated graph convolutions.

---

## 🔬 Verified 5-Seed Experimental Results (`n = 3,962` Test Hours)

Evaluated across seeds `[42, 123, 2026, 7, 100]` in original **Passengers / Hour** units:

| Rank | Architecture | Test RMSE (Mean ± Std) | Test MAE | WAPE (%) | R² | Standing |
|---:|:---|---:|---:|---:|---:|:---|
| 1 | **XGBoost Regressor** | **255.24 ± 1.02** | **165.65** | **5.08%** | **0.9831** | 🏆 **Best Overall** |
| 2 | **Existing MLP (Tuned Baseline)** | **308.17 ± 3.38** | **211.88** | **6.49%** | **0.9754** | 🥇 **Best Primary Neural** |
| 3 | **Standard GRU (Concatenation)** | 326.68 ± 8.69 | 235.59 | 7.22% | 0.9723 | Concat Baseline |
| 4 | **Proposed AFFN-GRU (Attention Fusion)** | 330.62 ± 4.04 | 229.73 | 7.04% | 0.9717 | Proposed Primary |
| 5 | **Extended AFFN-LSTM (Attention Fusion)** | 360.17 ± 19.16 | 249.48 | 7.65% | 0.9663 | Extension Primary |
| 6 | **Standard LSTM (Concatenation)** | 363.19 ± 15.05 | 262.48 | 8.04% | 0.9657 | Concat Baseline |
| 7 | Historical Average (Hour-of-Week) | 497.84 | 308.48 | 9.45% | 0.9357 | Statistical Baseline |

**Ablation Finding (2 seeds `[42, 123]`):** Removing noisy `t-1` weather features (`Exp B: Flow + Calendar Only`) improves GRU Test RMSE from `335.60` to `283.49 ± 5.29` and LSTM Test RMSE from `346.38` to `277.48 ± 1.30`, outperforming Tuned MLP (`308.17`). See [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md) and [PROJECT_AUDIT.md](PROJECT_AUDIT.md).

---

## 📂 Project Structure

```
OriginDestination/
├── Dataset/passenger_flow.csv      # Raw meteorological & hourly flow dataset
├── src/metroflow/                  # Modular ML pipeline (data, preprocessing, features,
│                                   # sequences, metrics, baselines, models, tuning,
│                                   # experiments, ablation, error_analysis, visualization,
│                                   # artifacts, inference, jobs)
├── scripts/                        # Offline CLI runners & benchmarks
├── models/                         # Saved .keras & .joblib model artifacts
├── artifacts/                      # Saved Train-fitted preprocessor & scalers (.joblib)
├── experiments/                    # Verified JSON/CSV metrics, predictions, metadata
├── reports/figures/                # 15 publication-quality PNG & SVG figures
├── tests/                          # Automated pytest unit & integration tests (15 tests)
├── Metro/ & MetroApp/              # Train-once, load-many Django web application
├── PROJECT_AUDIT.md                # Forensic audit of original codebase & fixes
├── EXPERIMENT_REPORT.md            # Complete empirical results & limitations
└── REPRODUCIBILITY.md              # Exact reproduction commands & environment specs
```

---

## 🚀 Local Quick Start & Reproduction

```bash
# 1. Install dependencies (Python 3.12 recommended)
pip install -r requirements.txt

# 2. (Optional) Re-run offline validation, experiments, ablation, and figures
python scripts/validate_dataset.py
python -u scripts/run_experiments.py
python -u scripts/run_ablation.py
python scripts/generate_reports.py

# 3. Run automated verification tests
python -m pytest tests/ -v

# 4. Launch the web application (loads cached artifacts in ~20-37ms, no startup training)
python manage.py runserver
```

- Access `http://127.0.0.1:8000/` and log in via **Admin Login** (`admin` / `admin`).

---

## ☁️ Deployment Notes (Docker / Render)

- Updated `Dockerfile` (`python:3.12-slim`) with `whitenoise`, `collectstatic`, and `KERAS_HOME=/tmp/.keras`.
- Pre-trained artifacts (`models/*.keras`, `models/xgboost.joblib`, `artifacts/*.joblib`, `experiments/*`, `reports/*`) should be committed/packaged with the image so Render serves cached results immediately without running heavy TensorFlow training on web requests.
- Remember not to overwrite production automatically before reviewing `git diff` and confirming tests locally.
