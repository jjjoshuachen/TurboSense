# 🔧 TurboSense — Industrial Predictive Maintenance Platform

> **Predict turbofan engine failures before they happen** using NASA C-MAPSS sensor data, multi-model ML pipelines (XGBoost + LSTM), and AI-generated maintenance reports.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch)](https://pytorch.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-006400)](https://xgboost.readthedocs.io)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.29%2B-ff4b4b?logo=streamlit)](https://streamlit.io)
[![Claude AI](https://img.shields.io/badge/Claude_AI-Anthropic-7C3AED)](https://anthropic.com)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Key Features](#-key-features)
- [Quick Start](#-quick-start)
- [Dataset](#-dataset)
- [Technical Deep Dive](#-technical-deep-dive)
- [Results](#-results)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)

---

## 🎯 Overview

**TurboSense** is a production-grade predictive maintenance platform that predicts the **Remaining Useful Life (RUL)** of turbofan engines. It demonstrates an end-to-end ML pipeline from raw sensor data to actionable maintenance decisions.

### The Problem

Industrial equipment failures are catastrophic — both economically (unplanned downtime costs [estimated $50B/year](https://www.emaint.com/resources/articles/cost-of-unplanned-downtime/) in manufacturing) and safety-wise. Predictive maintenance shifts from reactive "fix when broken" to proactive "fix before failure."

### The Solution

TurboSense ingests multivariate time-series sensor data, engineers degradation features, trains competing ML models, and produces prioritized maintenance schedules — with AI-generated reports bridging the gap between predictions and human decisions.

---

## 🏗 Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    TurboSense Pipeline                          │
│                                                                 │
│  ┌──────────┐   ┌──────────────┐   ┌─────────────────────────┐ │
│  │ NASA     │──▶│ Preprocessing│──▶│ Feature Engineering      │ │
│  │ C-MAPSS  │   │ • Normalize  │   │ • Rolling statistics     │ │
│  │ Sensor   │   │ • RUL labels │   │ • EMA smoothing          │ │
│  │ Data     │   │ • Filter     │   │ • Trend slopes           │ │
│  └──────────┘   └──────────────┘   │ • Health indicators      │ │
│                                     └───────────┬─────────────┘ │
│                                                 │               │
│                              ┌──────────────────┼────────┐      │
│                              ▼                  ▼        │      │
│                    ┌──────────────┐   ┌──────────────┐   │      │
│                    │   XGBoost    │   │    LSTM      │   │      │
│                    │ (Tabular)    │   │ (Sequence)   │   │      │
│                    └──────┬───────┘   └──────┬───────┘   │      │
│                           │                  │           │      │
│                           ▼                  ▼           │      │
│                    ┌─────────────────────────────────┐   │      │
│                    │    Model Evaluation & Compare    │   │      │
│                    │  RMSE │ MAE │ R² │ NASA Score   │   │      │
│                    └────────────────┬────────────────┘   │      │
│                                     │                    │      │
│                    ┌────────────────┼──────────────┐     │      │
│                    ▼                ▼              ▼     │      │
│             ┌────────────┐  ┌────────────┐ ┌──────────┐ │      │
│             │  Plotly     │  │ Claude AI  │ │Streamlit │ │      │
│             │  Viz        │  │ Report     │ │Dashboard │ │      │
│             └────────────┘  └────────────┘ └──────────┘ │      │
│                                                         │      │
└─────────────────────────────────────────────────────────┘      │
```

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| **Multi-Model Pipeline** | XGBoost (tabular) vs LSTM (sequential) with automated comparison |
| **Feature Engineering** | Rolling statistics, EMA, trend slopes, health indicators |
| **NASA Scoring** | Asymmetric scoring function reflecting real-world maintenance risk |
| **AI Reports** | Claude API generates actionable maintenance reports from predictions |
| **Interactive Dashboard** | Streamlit app with sensor explorer, model results, engine monitor |
| **Production Patterns** | Config-driven, modular, tested, GPU-accelerated |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+ 
- NVIDIA GPU with CUDA (optional, for LSTM acceleration)
- Anthropic API key (optional, for AI reports)

### Installation

```bash
# Clone the repository
git clone https://github.com/jjjoshuachen/TurboSense.git
cd TurboSense

# Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Install PyTorch with CUDA (adjust for your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### Download Data

```bash
# Option A: Download from Kaggle (recommended)
# Visit: https://www.kaggle.com/datasets/behrad3d/nasa-cmaps
# Extract .txt files to data/raw/

# Option B: Generate sample data for testing
python scripts/download_data.py --generate-sample
```

### Train Models

```bash
# Train both models (XGBoost + LSTM)
python scripts/train.py

# Train specific model
python scripts/train.py --model xgboost
python scripts/train.py --model lstm
```

### Launch Dashboard

```bash
streamlit run app/streamlit_app.py
```

### Run Tests

```bash
pytest tests/ -v
```

---

## 📊 Dataset

**NASA C-MAPSS** (Commercial Modular Aero-Propulsion System Simulation)

| Subset | Operating Conditions | Fault Modes | Train Engines | Test Engines |
|--------|---------------------|-------------|---------------|--------------|
| FD001  | 1                   | 1 (HPC)     | 100           | 100          |
| FD002  | 6                   | 1 (HPC)     | 260           | 259          |
| FD003  | 1                   | 2 (HPC+Fan) | 100           | 100          |
| FD004  | 6                   | 2 (HPC+Fan) | 249           | 248          |

Each record contains: `engine_id`, `cycle`, 3 operational settings, 21 sensor readings.

**RUL Label Strategy**: Piece-wise linear with cap at 125 cycles — early cycles show no measurable degradation, so we cap the target to avoid misleading large RUL values.

---

## 🔬 Technical Deep Dive

### Feature Engineering Pipeline

```python
Raw Sensors (14 informative) → Rolling Stats (mean, std) × [5, 10, 20] windows
                              → Exponential Moving Average (span=10)
                              → Trend Slopes (smoothed first derivative)
                              → Health Indicator (mean abs deviation)
                              → Cycle Features (normalized, quadratic)
                              → ~200+ engineered features
```

**Why these features?**
- **Rolling statistics** capture local degradation patterns within recent time windows
- **EMA** weights recent observations more heavily — sensitive to degradation onset
- **Trend slopes** quantify the rate of change — a suddenly increasing slope signals failure approach
- **Health indicator** provides a single composite degradation score

### Model Comparison: XGBoost vs LSTM

| Aspect | XGBoost | LSTM |
|--------|---------|------|
| **Input** | Flattened features per time step | Raw sensor sequences |
| **Temporal Modeling** | Via engineered features | Native sequence modeling |
| **Training Speed** | Fast (minutes) | Slower (GPU recommended) |
| **Interpretability** | Feature importance built-in | Black-box |
| **Data Efficiency** | Works well on small data | Needs more data |

### NASA Asymmetric Scoring

```
d = predicted_RUL - true_RUL

Early (d < 0):  s = exp(-d/13) - 1   ← Lower penalty
Late  (d ≥ 0):  s = exp(d/10) - 1    ← Higher penalty
```

**Why asymmetric?** In predictive maintenance, **failing to predict a failure** (late prediction) has catastrophic consequences (safety risk, unplanned downtime), while **predicting too early** (false alarm) only incurs maintenance cost.

### Claude AI Integration

The AI report module:
1. Collects model metrics and engine-level predictions
2. Structures data as prompt context (key prompt engineering technique)
3. Claude generates professional maintenance reports with risk tiers
4. Reports include: executive summary, risk assessment, priority schedule

---

## 📈 Results

Results on NASA C-MAPSS FD001 dataset:

| Model | RMSE (↓) | MAE (↓) | R² (↑) | NASA Score (↓) |
|-------|----------|---------|--------|-----------------|
| XGBoost | ~18-22 | ~14-17 | ~0.70+ | ~500-800 |
| LSTM | ~17-21 | ~13-16 | ~0.72+ | ~450-750 |

*Note: Exact values depend on random seeds and hyperparameter tuning.*

---

## 📁 Project Structure

```
TurboSense/
├── config/
│   └── config.yaml              # Centralized configuration
├── data/
│   └── raw/                     # NASA C-MAPSS .txt files
├── src/
│   ├── data_loader.py           # Data loading & preprocessing
│   ├── feature_engineering.py   # Feature engineering pipeline
│   ├── models/
│   │   ├── xgboost_model.py     # XGBoost RUL predictor
│   │   └── lstm_model.py        # LSTM neural network
│   ├── evaluation.py            # Metrics (RMSE, MAE, R², NASA Score)
│   ├── visualization.py         # Plotly interactive charts
│   └── ai_report.py             # Claude AI report generator
├── app/
│   └── streamlit_app.py         # Interactive web dashboard
├── scripts/
│   ├── download_data.py         # Data download/generation
│   └── train.py                 # Main training pipeline
├── tests/
│   └── test_pipeline.py         # Unit tests
├── outputs/
│   ├── figures/                 # Saved visualizations
│   ├── models/                  # Saved model weights
│   └── reports/                 # Generated reports
├── requirements.txt
└── README.md
```

---

## 🛠 Tech Stack

| Category | Technology | Purpose |
|----------|-----------|---------|
| **ML Framework** | PyTorch | LSTM neural network with CUDA acceleration |
| **Gradient Boosting** | XGBoost | Tree-based ensemble for tabular features |
| **Data Processing** | Pandas, NumPy, scikit-learn | Data manipulation, preprocessing, metrics |
| **Visualization** | Plotly | Interactive charts and dashboards |
| **Web Dashboard** | Streamlit | Rapid prototyping of ML dashboards |
| **AI Integration** | Anthropic Claude API | Automated maintenance report generation |
| **Configuration** | PyYAML | Centralized YAML-based config management |
| **Testing** | pytest | Unit testing for pipeline validation |

---

## 📄 License

This project is licensed under the MIT License.

---

## 🙏 Acknowledgments

- **NASA** — C-MAPSS turbofan engine degradation simulation dataset
- **Anthropic** — Claude AI for intelligent report generation
- **Community** — Inspired by NASA prognostics research and open-source PdM projects

---

<div align="center">
  <b>Built with 🔧 by Joshua Chen</b><br>
  <i>Bridging machine learning and industrial reliability engineering</i>
</div>
