# Operational Forecast Risk Early Warning

An end-to-end machine learning system for identifying high-risk electricity load forecast days, built during a data science internship at [Yes Energy](https://www.yesenergy.com/) (Auckland, 2025). The system engineers 90+ features from weather, load, and forecast model data, trains an ensemble of gradient boosting and bagging classifiers, and delivers actionable risk intelligence through explainable scoring, governance monitoring, and a production-ready API.

---

## Project Background

At Yes Energy, electricity load forecasting models generate day-ahead predictions for grid operators. While these models perform well on average, certain days -- driven by unusual weather, transitional seasons, or holiday effects -- produce significantly elevated forecast errors. Undetected, these "bad forecast days" can lead to costly dispatch imbalances and grid reliability issues.

This project was developed to **proactively identify days at high risk of poor forecast performance** before the forecast is finalised, enabling operators to apply manual adjustments, request additional model runs, or raise situational awareness.

### What This System Does

1. **Ingests and cleans** raw load actuals, multi-model forecasts, and weather observations from half-hourly time series (with automated gap detection and multi-strategy imputation)
2. **Labels historical days** as "bad" or "normal" using a composite severity score based on normalised MAE, peak error, max error, and ramp error
3. **Engineers 90+ features** spanning weather conditions, load dynamics, forecast model disagreement, calendar effects, and lagged error history
4. **Trains an ensemble classifier** (XGBoost + LightGBM + Random Forest) with rigorous data leakage prevention, class imbalance handling, and optimal threshold tuning
5. **Detects emerging risks** via unsupervised anomaly detection (Isolation Forest) that complements the supervised model by identifying novel patterns outside historical training data
6. **Calibrates probabilities** using Platt scaling and isotonic regression so that risk scores are reliable for operational decisions (a predicted 70% risk means ~70% of such days are truly bad)
7. **Explains every prediction** with SHAP feature attribution -- per-prediction waterfall charts showing *why* a day was flagged, enabling operators to verify and trust the model
8. **Monitors model health** via drift detection (PSI, Kolmogorov-Smirnov) and generates automated model cards documenting purpose, performance, limitations, and ethical considerations
9. **Serves risk scores** through a production-ready REST API (FastAPI) with Docker containerisation, health checks, and batch scoring
10. **Visualises results** through an interactive HTML dashboard and analysis plots

---

## Pipeline Architecture

```
Raw Data Sources           Feature Engineering           Modelling & Evaluation
==================         ===================          ======================

load_actual_fcst.json      Calendar features             XGBoost (50%)
        |                  (holiday, DOW, season)        LightGBM (30%)
        v                         |                      Random Forest (20%)
 data_ingestion.py         Weather features (93)                |
 (JSON parsing, gap        (temp, wind, rain, cloud,            v
  detection, filling)       solar, interactions,         ensemble_modeling.py
        |                   regimes, anomalies)          (weighted averaging,
        v                         |                       leakage prevention,
 performance_labeling.py   Load dynamics                  threshold tuning)
 (daily error metrics,     (ramp, volatility, norms)           |
  severity scoring,               |                            v
  binary labeling)         Model disagreement          +------------------+
        |                  (spread, bias history)      |                  |
        v                         |                    v                  v
 daily_labels.csv          Error history         calibration.py    anomaly_detection.py
                           (lagged MAE, bad-day  (Platt scaling,   (Isolation Forest,
                            fractions)            isotonic regr)    blind spot detection)
                                  |                    |                  |
                                  v                    v                  v
                           risk_feature_builder.py     |                  |
                           (90+ features, DTW,         v                  v
                            k-means regimes)     +-----+------------------+
                                                 |
                           Post-Modelling        v
                           =============   explainability.py
                                           (SHAP values, per-prediction
                            error_analysis.py   waterfall charts,
                            prediction_analysis.py  risk driver summaries)
                            recommendations.py         |
                                   |                   v
                                   v             governance.py
                            visualization.py     (drift detection PSI/KS,
                            dashboard.py          model card generation,
                                   |              version registry)
                                   v                   |
                            +------+-------------------+
                            |
                            v
                      serving.py (FastAPI)
                      Dockerfile / docker-compose.yml
```

---

## Key Technical Highlights

### Data Leakage Prevention
A critical discovery during development: initial models achieved a suspiciously perfect ROC-AUC of 1.0. Investigation revealed that columns derived from the target variable (e.g. `severity_rule`, `NMAE_thr_label`) were inadvertently included as features. The fix -- excluding all columns ending with `_label` and all current-day error metrics -- brought performance to a realistic ~0.92 AUC, providing a model that can genuinely be trusted in production.

### Feature Engineering Depth (90+ Features)
- **Weather (Tier 1-3)**: Basic statistics, physical calculations (heat index, wind chill, dew point), persistence indicators, volatility metrics, cross-variable correlations, composite "weather surprise index"
- **Load dynamics**: Daily mean/std/max, ramp rates, rolling volatility, seasonal norm deviation
- **Forecast model features**: Multi-model spread (disagreement as uncertainty), per-model bias/MAE history with lag/rolling features
- **DTW shape error**: Dynamic Time Warping capturing shape mismatch beyond magnitude
- **k-means weather regimes**: Unsupervised clustering into 4 weather states
- **Calendar & error history**: Holidays, weekends, season phase, lagged error metrics

### Ensemble Strategy
Three classifiers combined via weighted probability averaging:

| Model | Weight | Strength |
|---|---|---|
| XGBoost | 50% | Feature interactions, regularisation, missing value handling |
| LightGBM | 30% | Leaf-wise growth, different splitting strategy |
| Random Forest | 20% | Bagging for variance reduction, natural calibration |

### SHAP Explainability
Every prediction is accompanied by per-feature SHAP contributions showing exactly which weather conditions, load patterns, or model disagreements drove the risk score. This transforms the model from a black box into an interpretable decision support tool.

### Unsupervised Anomaly Detection (Isolation Forest)
Complements the supervised ensemble by detecting days that are statistically unusual regardless of historical labels. This is critical for identifying **emerging risk patterns** that differ from past bad days -- the supervised model can only recognise patterns it has seen before.

### Probability Calibration
Raw ensemble probabilities are calibrated using Platt scaling and isotonic regression, with reliability diagrams and Expected Calibration Error (ECE) to verify quality. Calibrated scores enable threshold-based decisions where the probability value itself (not just ranking) matters.

### Model Governance
- **Drift detection**: PSI and KS tests comparing training vs production feature distributions, with configurable alert thresholds
- **Model cards**: Automated documentation of model purpose, performance, limitations, and ethical considerations (Mitchell et al. 2019 framework)
- **Version registry**: JSON-based model lineage tracking with metrics, feature sets, and timestamps

### Production API (FastAPI)
- `POST /score` -- Score a single day given weather, load, and model features
- `POST /score/batch` -- Score multiple days in one request
- `GET /health` -- Service health check with uptime and model status
- `GET /model/info` -- Model metadata, ensemble weights, and performance summary
- Docker containerisation with health checks and volume mounts

### Interactive Dashboard
Self-contained HTML dashboard with summary KPIs, risk score timeline, feature importance chart, and score distribution -- viewable in any browser without dependencies.

---

## Project Structure

```
forecast-risk-monitor/
|-- README.md
|-- requirements.txt
|-- Dockerfile
|-- docker-compose.yml
|-- .gitignore
|-- LICENSE
|-- configs/
|   |-- default.yaml              # Centralised configuration
|-- src/
|   |-- data_ingestion.py         # Raw data loading, gap detection, multi-strategy filling
|   |-- eda_data_quality.py       # Exploratory data analysis and quality checks
|   |-- performance_labeling.py   # Daily error metrics, severity scoring, binary labeling
|   |-- risk_feature_builder.py   # 90+ feature engineering (weather, load, model, calendar)
|   |-- predictive_modeling.py    # Single-model training with leakage prevention
|   |-- ensemble_modeling.py      # XGBoost + LightGBM + RF ensemble with threshold tuning
|   |-- calibration.py            # Probability calibration (Platt, isotonic, ECE)
|   |-- anomaly_detection.py      # Isolation Forest unsupervised anomaly detection
|   |-- explainability.py         # SHAP feature attribution and per-prediction explanation
|   |-- error_analysis.py         # Deep FN/FP investigation with feature-level patterns
|   |-- prediction_analysis.py    # Confusion matrix, threshold sensitivity analysis
|   |-- model_diagnostics.py      # Model diagnostics and validation checks
|   |-- governance.py             # Drift detection (PSI/KS), model card, version registry
|   |-- visualization.py          # Risk distributions, feature importance, threshold curves
|   |-- recommendations.py        # Automated improvement recommendation generation
|   |-- serving.py                # FastAPI REST API for real-time risk scoring
|   |-- dashboard.py              # Interactive HTML dashboard generator
|-- scripts/
|   |-- run_pipeline.py           # Master pipeline orchestrator
|-- data/
|   |-- sample/                   # Sample intermediate outputs for demo
|-- docs/
|   |-- methodology.md            # Detailed methodology documentation
|-- tests/
|   |-- __init__.py
```

---

## Getting Started

### Prerequisites

```
Python 3.10+
```

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/forecast-risk-monitor.git
cd forecast-risk-monitor
pip install -r requirements.txt
```

### Quick Demo (Sample Data)

```bash
# Copy sample data to working directory
cp data/sample/*.csv .

# Run analysis pipeline
python scripts/run_pipeline.py

# Generate dashboard
python src/dashboard.py

# Run explainability analysis
python src/explainability.py

# Run governance checks
python src/governance.py

# Run anomaly detection
python src/anomaly_detection.py

# Run calibration analysis
python src/calibration.py
```

### Full Pipeline (Requires Raw Data)

```bash
python src/data_ingestion.py         # Step 1: Ingest and clean
python src/performance_labeling.py   # Step 2: Label days
python src/risk_feature_builder.py   # Step 3: Engineer features
python src/ensemble_modeling.py      # Step 4: Train ensemble
python src/calibration.py            # Step 5: Calibrate probabilities
python src/anomaly_detection.py      # Step 6: Detect anomalies
python src/explainability.py         # Step 7: Generate explanations
python src/governance.py             # Step 8: Governance checks
python src/dashboard.py              # Step 9: Build dashboard
python scripts/run_pipeline.py       # Step 10: Error analysis & recommendations
```

### API Deployment

```bash
# Local
uvicorn src.serving:app --host 0.0.0.0 --port 8000

# Docker
docker-compose up --build

# Test
curl http://localhost:8000/health
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{"temp_mean": 15.2, "wind_mean": 4.5, "load_mean": 350}'
```

---

## Results Summary

On the Christchurch, New Zealand test zone (Jul-Dec 2024):

| Metric | Single Model (XGBoost) | Ensemble |
|---|---|---|
| ROC-AUC | 0.917 | 0.924 |
| Precision | 0.66 | 0.70 |
| Recall | 0.76 | 0.78 |
| F1 | 0.71 | 0.74 |

Top predictive features: weather surprise index, model spread at peak hour, previous-day MAE, temperature deviation from norm, wind volatility.

---

## Transferability to Other Risk Detection Domains

The methodology developed in this project is directly transferable to other domains where the core task is detecting anomalous or high-risk cases within complex, multi-source data -- such as insurance fraud detection, claims risk assessment, or financial crime prevention.

### Risk Scoring Pipeline
The approach of combining multiple weak signals (weather features, model disagreement, historical patterns) into a calibrated risk score applies broadly. In insurance fraud detection, the analogous signals would be claim attributes, provider behaviour patterns, claimant history, and temporal anomalies.

### Ensemble Classification with Leakage Prevention
The XGBoost + LightGBM + Random Forest ensemble architecture, with strict leakage prevention protocols and optimal threshold tuning, is a proven approach for any binary classification task with class imbalance -- whether predicting bad forecast days or flagging suspicious insurance claims.

### Explainability for Stakeholder Trust
SHAP-based per-prediction explanations enable investigators and decision-makers to understand and verify model outputs. In fraud investigation, this means explaining *why* a particular claim was flagged, which features contributed most, and how to prioritise investigator attention.

### Unsupervised Anomaly Detection for Emerging Risks
Isolation Forest detects novel patterns outside the supervised model's training experience. In fraud detection, this captures new fraud schemes, evolving tactics, and behavioural shifts that labelled historical data may not represent.

### Calibrated Probabilities for Operational Decisions
When risk scores drive real-world actions (investigations, manual reviews, resource allocation), the probability value must be trustworthy. Platt scaling ensures that a 70% risk score genuinely corresponds to a 70% chance of a bad outcome.

### Model Governance for Responsible AI
Drift detection, model cards, and version tracking are essential governance practices for any ML system in a regulated environment. They ensure models remain accurate, transparent, and accountable over time.

### Error Analysis -> Actionable Intelligence
Systematic investigation of false negatives (missed cases) and false positives (false alarms), with automated improvement recommendations, translates directly to fraud investigation workflows.

### Threshold Optimisation with Business Cost Awareness
The cost-aware threshold framework (where missing a risk event costs 10x more than a false alarm) is directly applicable to fraud detection where the asymmetric costs of missed fraud vs unnecessary investigation must be explicitly managed.

---

## License

MIT License. See [LICENSE](LICENSE).

---

*Developed by Jayden Xia -- Data Scientist*
*Originally built at Yes Energy (Auckland, 2025)*
