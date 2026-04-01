# Methodology

Detailed description of the analytical methodology used in the Forecast Risk Monitor.

## 1. Problem Definition

Electricity load forecasting models produce day-ahead predictions at half-hourly granularity. On most days, forecast accuracy is acceptable. However, a minority of days (~20%) exhibit significantly elevated errors due to unusual weather, transitional seasonal conditions, holidays, or other factors. The goal is to predict  --  before the forecast day arrives  --  whether a given day will be a "bad forecast day", enabling preemptive operational action.

## 2. Performance Labeling

Each historical day is labeled based on multiple normalised error metrics:

- **NMAE** (Normalised Mean Absolute Error): `MAE / peak_load`
- **PEAK_E_NORM**: Peak-hour forecast error normalised by peak load
- **MAXE_NORM**: Maximum single-interval error normalised by peak load
- **RAMP_NMAE**: Ramp (rate-of-change) error normalised by peak load

A composite severity score is computed as a weighted sum:

```
severity = 0.4 * NMAE + 0.3 * PEAK_E_NORM + 0.3 * MAXE_NORM
```

Days exceeding the 80th-percentile severity threshold are labeled `bad_binary = 1`.

## 3. Feature Engineering

### 3.1 Weather Features (~93 features)

Extracted from half-hourly weather observations and aggregated to daily level:

**Basic statistics** (per variable): mean, min, max, range, lag-1, ramp (day-over-day change)

**Physical calculations**:
- CDD/HDD (cooling/heating degree days, base 18C)
- Heat index (Rothfusz equation)
- Wind chill (NOAA formula)
- Dew point (Magnus approximation)

**Persistence**: Consecutive-day counts for hot, cold, rainy, windy, cloudy conditions

**Anomaly detection**:
- Temperature deviation from day-of-year climatology
- Solar radiation deviation from climatology
- Composite "weather surprise index" (multi-variable anomaly magnitude)
- Extreme weather event count

**Cross-variable interactions**:
- Wind chill effect, apparent temperature
- Solar-cloud mismatch, thermal load pressure
- 30-day rolling cross-correlations (temp-solar, wind-rain, cloud-solar)

**Weather regimes**: k-means clustering (k=4) of weather state vectors to capture non-linear regime effects

### 3.2 Load Dynamics (~15 features)

- Daily load statistics: mean, std, max
- Ramp rates: mean absolute and max ramp
- Rolling 7-day and 30-day averages (lagged to avoid leakage)
- Relative volatility: `load_std_roll7 / load_mean_roll7`
- Deviation from month-by-DOW normal
- Temperature-load sensitivity (rolling 7-day regression slope)

### 3.3 Forecast Model Features (~20 features)

- Multi-model spread (max - min across models) as an uncertainty proxy
- Per-model MAE and MBE (mean bias error) per day
- Lagged and 7-day rolling MAE/MBE history
- Bias sign persistence (rolling 7-day sign of MBE)
- Spread trend over 7 days

### 3.4 DTW Shape Error

Dynamic Time Warping distance between normalised actual and forecast load curves. This captures shape mismatch (e.g. shifted peak timing) that magnitude-based metrics miss. Only the lag-1 (previous day) DTW is exposed as a feature to avoid leakage.

### 3.5 Calendar & Error History

- Day of week, month, season (Southern Hemisphere), season phase
- Holiday flags (parsed from .swt configuration files), holiday adjacency
- Business day indicator
- Lagged error metrics: previous-day MAE, NMAE, max error
- Rolling 7-day bad-day fraction

## 4. Modelling

### 4.1 Leakage Prevention

Strict exclusion of columns that encode or derive from the target variable:
- Current-day error metrics (MAE, MBE, NMAE, etc.)  --  excluded because they are computed from the actual load, which is unknown at prediction time
- All columns ending with `_label` or `_thr`  --  excluded because they are direct transformations of the severity score

Only lagged (shift >= 1 day) and rolling features based on prior days are retained.

### 4.2 Class Imbalance Handling

Bad days represent ~20% of samples. Addressed via:
- `scale_pos_weight` (XGBoost)
- `is_unbalance=True` (LightGBM)
- `class_weight='balanced'` (Random Forest)

### 4.3 Ensemble Architecture

Three models trained independently on the same train/validation/test split:

| Model | Weight | Key Hyperparameters |
|---|---|---|
| XGBoost | 0.50 | n_estimators=300, max_depth=6, lr=0.05, subsample=0.8 |
| LightGBM | 0.30 | n_estimators=300, max_depth=6, lr=0.05, min_child_samples=10 |
| Random Forest | 0.20 | n_estimators=200, max_depth=12, min_samples_leaf=5 |

Ensemble probability: `P_ensemble = 0.5 * P_xgb + 0.3 * P_lgbm + 0.2 * P_rf`

### 4.4 Threshold Optimisation

The classification threshold is tuned on the validation set by sweeping from 0.05 to 0.95 and selecting the threshold that minimises a cost function:

```
Cost = FN * cost_miss + FP * cost_alarm
```

where `cost_miss >> cost_alarm` reflects the operational reality that missing a bad day is far more costly than raising a false alert.

## 5. Error Analysis

### 5.1 False Negative Investigation

For each missed bad day, the system records:
- Risk score and distance to threshold ("close miss" if within 0.05)
- Feature profile comparison: how do missed days differ from correctly caught days?
- Weather pattern comparison: which weather variables differ most between FN and TP cases?

### 5.2 False Positive Investigation

For each false alarm:
- Risk score and margin above threshold
- Feature comparison with true negatives
- Identification of "hard negatives" that legitimately looked risky

### 5.3 Threshold Sensitivity Analysis

A sweep table showing precision, recall, F1, and false-negative/false-positive counts at every threshold from 0.05 to 0.95.

### 5.4 Automated Recommendations

The system generates prioritised recommendations, e.g.:
1. **Threshold adjustment**  --  with specific before/after FN/FP counts
2. **Feature engineering**  --  suggested new features based on FN patterns
3. **Model ensemble refinement**  --  potential weight adjustments based on per-model error profiles

## 6. Evaluation Protocol

- **Temporal split**: Train on 2022-01 to 2024-06, validate on 2024-07 to 2024-09, test on 2024-10 to 2024-12
- **Primary metric**: ROC-AUC (for ranking quality)
- **Decision metrics**: Precision, Recall, F1 at the optimal threshold
- **Calibration**: Brier score for probability quality
- **Robustness**: Comparison of single-model vs. ensemble performance
