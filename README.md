# MetroFlow Intelligence 🚇🧠
### Intelligent Adaptive Feature Fusion Network for Origin-Destination Passenger Flow Forecasting in Metro Systems

[![Live Demo](https://img.shields.io/badge/Live_Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=white)](https://metroflow-intelligence.onrender.com)
[![Python](https://img.shields.io/badge/Python-3.7-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-1.14-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Django](https://img.shields.io/badge/Django-2.1.7-092E20?style=for-the-badge&logo=django&logoColor=white)](https://www.djangoproject.com/)
[![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

> 🌐 **Live Production Deployment**: [https://metroflow-intelligence.onrender.com](https://metroflow-intelligence.onrender.com)

A deep spatial-temporal learning platform designed to capture inter-station topological graphs, recurrent passenger flow transitions, and environmental meteorological factors for accurate Origin-Destination (OD) demand forecasting across urban transit networks.

---

## 📌 Executive Summary

Accurate origin-destination (OD) passenger flow prediction is crucial for modern smart city transportation systems, enabling dynamic rolling stock dispatch, station crowd prevention, and energy-efficient timetable scheduling.

**MetroFlow Intelligence** integrates:
- **Spatial Topology Learning**: 2D Enhanced Multi-Graph Convolutions (EMGC) capturing spatial network connectivity across metro stations.
- **Temporal Sequence Modeling**: Bidirectional Gated Recurrent Units (Bi-GRU) and Long Short-Term Memory (LSTM) cells capturing diurnal and peak-hour periodicity.
- **Adaptive Feature Fusion**: Multi-source attention weighting weather indices, air quality, temporal intervals, and ticketing volume.

---

## 🔬 Evaluated Forecasting Architectures

| Model Architecture | Paradigm | Key Characteristics | Normalized RMSE | Normalized MAPE | Standing |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Existing MLP Regressor** | Traditional Baseline | Dense feedforward layers without graph preservation | `0.2752` | `0.2318` | Baseline |
| **Proposed AFFN (EMGC-GRU)** | Published Reference | 2D Graph Convolutions + Bi-GRU + Attention Fusion | **`0.2498`** | **`0.2012`** | 🏆 **Top Accuracy** |
| **Extended AFFN (EMGC-LSTM)**| Academic Extension | 2D Graph Convolutions + Recurrent LSTM gating | `0.2858` | `0.2415` | Extension Study |

*All architectures are evaluated on an identical 20% holdout test partition (1,000 sequential observations) with zero data leakage.*

---

## 🛠️ Technology Stack

- **Core Language**: Python 3.7
- **Deep Learning Frameworks**: TensorFlow 1.14 / Keras 2.3
- **Spatial & Temporal Modeling**: Graph Convolutions (EMGC), Bidirectional GRU, LSTM
- **Backend & Web Framework**: Django 2.1.7 (Python Web Framework)
- **Production Server**: Gunicorn WSGI Server (Dockerized Container)
- **Data Engineering**: Pandas, NumPy, Scikit-Learn
- **Visualization**: High-Resolution Matplotlib (Automated Base64 plot rendering)
- **Database**: SQLite3
- **UI/UX Design**: Custom Enterprise SaaS Dashboard Design System (Inter & Manrope Typography)

---

## 🌐 Live Cloud Deployment

The application is deployed and live on Render:
👉 **[https://metroflow-intelligence.onrender.com](https://metroflow-intelligence.onrender.com)**

- **Public Presentation**: Interactive metro network topology SVG, research objectives, 8-stage methodology pipeline, and architecture comparison.
- **Admin Authentication**: Secure admin login (`admin` / `admin`).
- **Analytics Platform**: Full dataset preview, real-time model evaluation plots, and quantitative benchmark dashboards.

---

## 📂 Project Architecture

```
OriginDestination/
├── Dataset/
│   └── passenger_flow.csv          # Preprocessed metro OD transaction records
├── Metro/                          # Django project configuration
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
├── MetroApp/                       # Core Django application module
│   ├── static/
│   │   ├── style.css               # Design system & responsive layout engine
│   │   └── images/                 # Static graphical assets
│   ├── templates/                  # Production UI templates
│   │   ├── index.html              # Public presentation website & interactive SVG
│   │   ├── AdminLogin.html         # Admin authentication screen
│   │   ├── base.html               # Authenticated 2-column sidebar shell
│   │   ├── AdminScreen.html        # Executive analytics dashboard
│   │   ├── LoadDataset.html        # Dataset management & CSV previewer
│   │   ├── ModelDetail.html        # Dedicated model evaluation dashboard
│   │   └── ComparisonDashboard.html# Multi-model benchmarking suite
│   ├── urls.py                     # Route declarations
│   └── views.py                    # ML execution pipeline & route controllers
├── model/
│   ├── affn_weights.hdf5           # Pretrained weights for Proposed AFFN (EMGC-GRU)
│   └── extension_weights.hdf5      # Pretrained weights for Extended AFFN (EMGC-LSTM)
├── Dockerfile                      # Production Docker container definition
├── .dockerignore                   # Docker build ignore rules
├── db.sqlite3                      # SQLite database
├── manage.py                       # Django CLI manager
├── requirements.txt                # Python package dependencies
├── run.bat                         # One-click Windows launch script
└── README.md                       # Documentation
```

---

## 🚀 Local Quick Start Guide

### Prerequisites
- Python 3.7 (Recommended for TensorFlow 1.14 / Keras 2.3 compatibility)
- Git

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/vinaybethala/metroflow-intelligence.git
   cd metroflow-intelligence
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application:**
   - On Windows, double-click **`run.bat`**, or execute:
   ```bash
   python manage.py runserver
   ```

4. **Access the portal:**
   - Open your browser to `http://127.0.0.1:8000/`
   - Explore the public presentation homepage, interactive SVG topology, and research methodology.
   - Click **Admin Login** in the top-right corner to access the analytics suite (`admin` / `admin`).

---

## 👥 Academic Team & Project Credits

Final Year B.Tech CSE (AI & ML) Project Demonstration  
**Department of Computer Science and Engineering (Artificial Intelligence & Machine Learning)**  
**St. Peter's Engineering College, Hyderabad**

- **Student Researchers**:
  - **B. Vinay** (23BK1A6611)
  - **P. Vishwachandra** (23BK1A6639)
  - **K. Rameshwari** (23BK1A6619)

- **Project Research Guide**:
  - **Dr. P. Dileep**, Professor, Department of CSE

---

## 📜 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
