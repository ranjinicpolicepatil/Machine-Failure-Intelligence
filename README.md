# MACHINE FAILURE INTELLIGENCE SYSTEM
### Probability-Based Industrial Failure Prediction and Statistical Reliability Analysis

![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B.svg)
![Status](https://img.shields.io/badge/Status-Enterprise--Ready-success.svg)
![Domain](https://img.shields.io/badge/Domain-Industrial%20Reliability%20%26%20Predictive%20Maintenance-0F172A.svg)

---

## Executive Overview

The **Machine Failure Intelligence System** is an enterprise-grade industrial engineering and machine learning platform engineered to predict mechanical equipment failure, diagnose operating stresses, and perform rigorous statistical reliability modeling. Built on mathematical probability distributions, unsupervised pattern discovery, and interpretable machine learning, the system bridges real-time factory telemetry with quantitative reliability engineering directives.

The application serves chief reliability engineers, plant operations managers, and predictive maintenance data scientists by translating complex multi-sensor streams into actionable maintenance prioritization queues.

---

## Core Analytical Architecture & The 12 Modules

The system is architected into 12 distinct, fully functional analytical modules:

```
┌────────────────────────────────────────────────────────────────────────┐
│                   MACHINE FAILURE INTELLIGENCE SYSTEM                  │
├───────────────────────────────────┬────────────────────────────────────┤
│ 1. Executive Dashboard            │ 7. Machine Failure Prediction      │
│ 2. Sensor Intelligence            │ 8. Reliability & Survival Analysis │
│ 3. Cumulative Stress Analysis     │ 9. Change-Point Detection          │
│ 4. Pre-Failure Timeline           │ 10. Machine Stress Simulator       │
│ 5. Failure Pattern Discovery      │ 11. Multi-Machine Comparison       │
│ 6. Statistical Distribution Lab   │ 12. Automated Engineering Report   │
└───────────────────────────────────┴────────────────────────────────────┘
```

### Module Breakdown

1. **Executive Dashboard**: Real-time fleet KPI metrics (total fleet, failure volume, operational availability, breakdown rates), failure mechanism distribution (TWF, HDF, PWF, OSF, RNF), and production variant reliability comparisons (Types L, M, H).
2. **Sensor Intelligence**: Descriptive statistical moments (Mean, Standard Deviation, Skewness, Kurtosis, Interquartile Range, Median, Range), Pearson linear and Spearman rank correlation matrices, and multi-sensor outlier identification via Tukey's IQR and standardized Z-scores.
3. **Cumulative Stress Analysis**: Normalized composite stress modeling combining Thermal, Mechanical Torque, Kinematic Speed, and Cutting Tool Wear degradation. Includes dynamic weight normalization ($\sum w_j = 1$) and fleet stress categorization (Nominal, Elevated, Critical).
4. **Pre-Failure Behaviour Timeline**: Temporal window analysis ($\pm k$ observations centered at recorded failure events). Analyzes multi-sensor drift trajectories with 95% confidence intervals and provides a formal industrial audit distinguishing statistical correlation from proven laboratory causation.
5. **Failure Pattern Discovery**: Pure-vectorized K-Means clustering with K-Means++ initialization to discover operating regimes without external binary dependencies. Includes Elbow inertia curves, Silhouette optimization, 2D/3D PCA SVD projections, and operating archetype radar profiles.
6. **Statistical Distribution Laboratory**: Maximum Likelihood Estimation (MLE) fitting of **Normal**, **2-Parameter Weibull**, **Exponential**, and discrete **Poisson** distributions. Generates empirical vs theoretical PDF/CDF overlays, Kolmogorov-Smirnov goodness-of-fit statistics, and model selection ranking via Akaike Information Criterion (AIC) and Bayesian Information Criterion (BIC).
7. **Machine Failure Prediction**: Class-imbalance-handled predictive modeling comparing **Balanced Logistic Regression**, **Industrial Random Forest** (bagging ensemble with sub-feature sampling), and **Industrial Gradient Boosting** (logistic loss pseudo-residuals with shrinkage). Strict zero-leakage guarantee by purging failure cause flags. Provides interactive confusion matrices, ROC/PR curves, threshold sliders ($\tau$), and local SHAP waterfall attributions.
8. **Reliability & Survival Analysis**: Weibull lifetime survival modeling: Reliability $R(t)$, Cumulative Failure $F(t)$, and Instantaneous Hazard Rate $\lambda(t)$. Calculates characteristic life ($\eta$), shape parameter ($\beta$), Mean Time to Failure ($MTTF$), and $B_{10}$ / $B_{50}$ replacement thresholds. Distinguishes cross-sectional snapshot classification from longitudinal survival cohorts.
9. **Statistical Change-Point Detection**: Two-Sided Cumulative Sum (**CUSUM**) quality control charts and moving-window variance divergence detectors to flag localized sensor parameter drift and early-stage structural degradation.
10. **Machine Stress-Test Simulator**: Interactive Digital Twin sandbox to simulate synthetic parameter injections across canonical scenarios (Heat Wave, Heavy Overstrain, Power Anomaly, Worn Tool Fatigue, Custom). Displays real-time failure probability gauges and deterministic physical failure checks with persistent simulation badges.
11. **Multi-Machine Comparison**: Fleet-wide Composite Risk Ranking combining ML failure probability ($50\%$), Cumulative Stress Index ($30\%$), and Tool Wear depletion ($20\%$). Generates actionable 4-tier inspection priority queues (Priority 1: Immediate Halt to Priority 4: Nominal) with side-by-side radar and parallel coordinates overlays.
12. **Automated Engineering Report**: One-click in-memory compilation of official PDF reliability inspection reports via ReportLab. Includes executive summaries, sensor baselines, ML model leaderboards, Weibull lifetime parameters, and formal sign-off blocks.

---

## Mathematical Formulations

### 1. Cumulative Stress Index (CSI)
$$CSI = \left( w_{\text{thermal}} \cdot S_{\text{thermal}} + w_{\text{torque}} \cdot S_{\text{torque}} + w_{\text{speed}} \cdot S_{\text{speed}} + w_{\text{wear}} \cdot S_{\text{wear}} \right) \times 100$$
where $S_j \in [0, 1]$ represents normalized deviation from physical thresholds, and $\sum w_j = 1$.

### 2. Weibull Lifetime Reliability
- **Reliability Function**:
  $$R(t) = \exp\left(-\left(\frac{t}{\eta}\right)^\beta\right)$$
- **Instantaneous Hazard Rate**:
  $$\lambda(t) = \frac{\beta}{\eta} \left(\frac{t}{\eta}\right)^{\beta - 1}$$
- **Mean Time to Failure (MTTF)**:
  $$MTTF = \eta \cdot \Gamma\left(1 + \frac{1}{\beta}\right)$$
- **$B_{10}$ Component Replacement Life**:
  $$t_{10} = \eta \cdot [-\ln(0.90)]^{1/\beta}$$

### 3. Two-Sided CUSUM Control Chart
$$S_i^+ = \max(0, S_{i-1}^+ + (z_i - k)), \quad S_i^- = \max(0, S_{i-1}^- - (z_i + k))$$
Signal change point when $S_i^+ > h$ or $S_i^- > h$.

### 4. Information Criteria (Penalized Likelihood)
$$AIC = 2k - 2\ln(L), \quad BIC = k\ln(n) - 2\ln(L)$$

### 5. Additive Local SHAP Attribution
$$f(x^*) = \mathbb{E}[f(X)] + \sum_{j=1}^p \phi_j(x^*)$$

---

## Dataset Description

The system utilizes the **UCI AI4I 2020 Predictive Maintenance Dataset**, an industry benchmark reflecting 10,000 operational records:

| Column Header | Engineering Unit | Physical Description |
| :--- | :--- | :--- |
| `UDI` | Integer (1 - 10,000) | Unique observation record index |
| `Product ID` | String | Variant letter (L/M/H) + serial number |
| `Type` | Categorical | Product quality variant: L (50%), M (30%), H (20%) |
| `Air temperature [K]` | Kelvin | Factory ambient environmental temperature (~300 K) |
| `Process temperature [K]` | Kelvin | Heat generated during metal machining (~310 K) |
| `Rotational speed [rpm]` | Revolutions per minute | Spindle rotational velocity (1168 to 2886 rpm) |
| `Torque [Nm]` | Newton-meters | Mechanical drive torque (3.8 to 76.6 Nm) |
| `Tool wear [min]` | Minutes | Accumulated cutting edge wear time (0 to 253 min) |
| `Machine failure` | Binary (0 / 1) | Target failure label (3.39% positive failure rate) |
| `TWF` | Binary flag | Tool Wear Failure flag (Wear $\ge 200$ min) |
| `HDF` | Binary flag | Heat Dissipation Failure ($\Delta T < 8.6\text{ K} \land \text{RPM} < 1380$) |
| `PWF` | Binary flag | Power Failure ($P < 3.5\text{ kW} \lor P > 9.0\text{ kW}$) |
| `OSF` | Binary flag | Overstrain Failure ($\text{Torque} \times \text{Wear} > \text{Threshold}$) |
| `RNF` | Binary flag | Random Stochastic Failure (0.1% independent probability) |

> **Anti-Leakage Engineering Rule**: The flags `TWF`, `HDF`, `PWF`, `OSF`, `RNF`, `UDI`, and `Product ID` are strictly excluded from the predictive training matrix. Features are restricted to real-time telemetry and domain-grounded physical features ($\Delta T$, Mechanical Power in kW, Torque-Wear interaction).

---

## Project Structure

```
Machine_Failure_Intelligence/
│
├── .streamlit/
│   └── config.toml                  # Dark navy/blue theme and server parameters
│
├── data/
│   └── ai4i2020.csv                 # Official UCI AI4I 2020 benchmark dataset
│
├── src/
│   ├── __init__.py                  # Source package initializer
│   ├── config.py                    # Constants, color palette, telemetry definitions
│   ├── data_loader.py               # Dataset ingestion, CSV upload, validation, synthetic fallback
│   ├── preprocessing.py             # Feature engineering, scaling, anti-leakage feature matrix
│   ├── statistics.py                # Moments, Pearson/Spearman correlations, IQR/Z-score outliers
│   ├── stress_analysis.py           # Cumulative stress index, weight tuning, trend tracking
│   ├── failure_timeline.py          # Pre-failure window extraction, drift, causation audit
│   ├── clustering.py                # Pure-NumPy K-Means, K-Means++, SVD PCA, radar profiling
│   ├── distributions.py             # Normal, Weibull, Expon, Poisson, MLE, KS-test, AIC/BIC
│   ├── ml_models.py                 # Balanced LogReg, Industrial RF, Industrial Gradient Boosting
│   ├── shap_explainer.py            # Local waterfall and global SHAP attribution engine
│   ├── reliability.py               # Weibull reliability R(t), hazard λ(t), MTTF, B10, B50
│   ├── change_point.py              # Two-sided CUSUM, rolling divergence change-point detection
│   ├── simulator.py                 # Digital twin stress scenarios, physical failure checks
│   ├── fleet_comparison.py          # Fleet composite risk scoring, priority queue ranking
│   ├── reporting.py                 # ReportLab official PDF reliability inspection report generator
│   └── visualizer.py                # Dark theme Plotly interactive visualizations and charts
│
├── app.py                           # Master Streamlit dashboard with 12 interactive modules
├── requirements.txt                 # Pinned Python package dependencies
└── README.md                        # Complete engineering documentation and execution guide
```

---

## Installation & Execution Instructions

### Prerequisites
- Python 3.10, 3.11, 3.12, 3.13, or 3.14
- Standard web browser (Chrome, Edge, Firefox, Safari)

### 1. Clone or Open Project Repository
```bash
cd "c:\Users\RANJINI POLICEPATIL\OneDrive\Desktop\Machine_Failure_Intelligence"
```

### 2. (Optional) Create and Activate Virtual Environment
```bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate
```

### 3. Install Required Dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the Streamlit Intelligence Platform
```bash
streamlit run app.py
```
Upon execution, your default browser will open the application at `http://localhost:8501`.

---

## Industrial Integrity & Mathematical Validation

1. **Deterministic Reproducibility**: All random operations (stratified train/test splitting, K-Means++ centroid initialization, Random Forest bootstrap sampling, Gradient Boosting subsampling) utilize fixed random seeds (`random_state=42`) ensuring mathematical consistency across sessions.
2. **True Probabilities & Real Results**: No mock metrics, placeholder graphs, or hardcoded scores exist in the codebase. Every metric (confusion matrices, ROC curves, AIC/BIC rankings, Weibull hazard curves) is dynamically evaluated from live data.
3. **Synthetic Data Transparency**: Any simulated data (fallback telemetry generator, Digital Twin stress simulator) is persistently flagged with clear visual banners (`[SIMULATION MODE ACTIVE: Synthetic Parameter Injection]`), strictly preventing confusion with real industrial measurements.
4. **Robust Binary Independence**: Custom core algorithms (K-Means, Random Forest, Gradient Boosting, SHAP local attributions) are built in pure NumPy and SciPy, ensuring complete resilience against OS-level binary policy restrictions (e.g. Windows Defender Application Control / Smart App Control).

---

## License & Citation
Developed for advanced predictive maintenance and industrial reliability research.
Dataset Citation: *AI4I 2020 Predictive Maintenance Dataset. UCI Machine Learning Repository (Dua, D. and Graff, C., 2020).*
