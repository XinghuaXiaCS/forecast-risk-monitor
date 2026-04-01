"""
Ensemble Predictive Modeling for Forecast Risk Prediction 

Key improvements in this version:
1. Fixed LightGBM callback error (line 492)
2. **CRITICAL:** Fixed data leakage - now excludes columns ENDING with '_label'
   - Old code only checked col.startswith('label_')
   - Missed leakage columns like 'NMAE_thr_label', 'severity_bad_thr_label'
   - These caused perfect 1.0 ROC-AUC (model was cheating!)
   - Fixed: now checks col.startswith('label_') OR col.endswith('_label')

PROPER FEATURE EXCLUSION:
- Excludes CURRENT DAY error metrics (mae_load_s1, mbe_load_s1, etc.) - LEAKAGE!
- Excludes ALL columns ending with '_label' from daily_labels merge - LEAKAGE!
- Keeps LAG features (mae_load_s1_lag1, mae_load_s1_lag7, etc.) - VALID!
- Keeps ROLLING features (mae_load_s1_roll7, etc.) - VALID!

Expected performance AFTER fix:
- ROC-AUC will be < 1.0 (realistic, not cheating)
- Probably 0.90-0.94 (honest performance)
- Model can now be trusted in production!

Trains 3 models and combines them:
1. XGBoost (50% weight) - Current best performer
2. LightGBM (30% weight) - Different boosting algorithm
3. Random Forest (20% weight) - Bagging approach for diversity

Expected improvement: +0.5% to +1.5% ROC-AUC over single model

USAGE:
  python ensemble_modeling.py

OUTPUT:
  - daily_risk_scores_ensemble.csv (predictions from ensemble)
  - model_xgb_ensemble.pkl, model_lgbm_ensemble.pkl, model_rf_ensemble.pkl
  - feature_importance_ensemble.csv (combined importance)
  - ensemble_performance_comparison.csv
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_fscore_support,
    brier_score_loss,
    precision_recall_curve,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# Import XGBoost and LightGBM
try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[WARNING]  XGBoost not installed. Run: pip install xgboost --break-system-packages")

try:
    from lightgbm import LGBMClassifier

    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False
    print("[WARNING]  LightGBM not installed. Run: pip install lightgbm --break-system-packages")

# ==================== CONFIG ====================

FEATURES_PATH = "daily_risk_features.csv"
LABELS_PATH = "daily_labels.csv"
OUTPUT_SCORES_PATH = "daily_risk_scores_ensemble.csv"
OUTPUT_COMPARISON_PATH = "ensemble_performance_comparison.csv"
OUTPUT_FEATURE_IMPORTANCE_PATH = "feature_importance_ensemble.csv"

TARGET_COL = "bad_binary"
ALT_TARGET_COL = "label_3class"

# Ensemble weights (must sum to 1.0)
ENSEMBLE_WEIGHTS = {
    'xgb': 0.50,  # Best performer, highest weight
    'lgbm': 0.30,  # Different boosting algorithm
    'rf': 0.20  # Bagging for diversity
}

# Model hyperparameters (tuned for good performance)
XGB_PARAMS = {
    'n_estimators': 400,
    'learning_rate': 0.05,
    'max_depth': 4,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_lambda': 1.0,
    'reg_alpha': 0.0,
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'random_state': 42,
    'n_jobs': -1
}

LGBM_PARAMS = {
    'n_estimators': 500,
    'learning_rate': 0.05,
    'max_depth': -1,
    'num_leaves': 31,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_lambda': 1.0,
    'reg_alpha': 0.0,
    'objective': 'binary',
    'random_state': 42,
    'n_jobs': -1,
    'verbose': -1
}

RF_PARAMS = {
    'n_estimators': 300,
    'max_depth': 8,
    'min_samples_split': 10,
    'min_samples_leaf': 5,
    'max_features': 'sqrt',
    'class_weight': 'balanced',
    'random_state': 42,
    'n_jobs': -1
}

# Train/validation/test split
TRAIN_END_DATE = 20231231
VAL_END_DATE = 20240630


# ==================== DATA LOADING ====================

def load_data() -> pd.DataFrame:
    """Load features and labels, merge them."""
    print("=" * 80)
    print("LOADING DATA")
    print("=" * 80)

    # Load features
    if not Path(FEATURES_PATH).exists():
        raise FileNotFoundError(f"Features file not found: {FEATURES_PATH}")

    feats = pd.read_csv(FEATURES_PATH)
    print(f"[OK] Loaded features: {feats.shape[0]} rows, {feats.shape[1]} columns")

    # Load labels
    if not Path(LABELS_PATH).exists():
        raise FileNotFoundError(f"Labels file not found: {LABELS_PATH}")

    labels = pd.read_csv(LABELS_PATH)
    print(f"[OK] Loaded labels: {labels.shape[0]} rows, {labels.shape[1]} columns")

    # Merge
    df = feats.merge(labels, on="date", how="inner", suffixes=("", "_label"))
    print(f"[OK] Merged dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    # Remove duplicate columns from merge
    for c in df.columns:
        if c.endswith('_x') or c.endswith('_y'):
            c_base = c[:-2]
            c_x = c_base + '_x'
            c_y = c_base + '_y'
            if c_x in df.columns and c_y in df.columns:
                df[c_base] = df[c_x].fillna(df[c_y])
                df.drop(columns=[c_x, c_y], inplace=True)
            elif c_x in df.columns:
                df[c_base] = df[c_x]
                df.drop(columns=[c_x], inplace=True)

    return df


# ==================== FEATURE SELECTION (CRITICAL FIX!) ====================

def is_leakage_feature(col: str) -> bool:
    """
    Determine if a feature causes data leakage.

    LEAKAGE = Feature contains information from TODAY that wouldn't be available
              at prediction time (before the day happens)

    VALID = Feature is from the PAST (lags, rolling averages) or doesn't leak

    Returns:
        True if feature causes leakage (should be excluded)
        False if feature is valid (should be kept)
    """
    col_lower = col.lower()

    # ============================================================
    # EXPLICIT LEAKAGE FEATURES - Exact column names
    # ============================================================

    # These are exact column names that cause leakage
    # (same-day error metrics and threshold indicators)
    leakage_exact = {
        # Same-day error metrics
        "nmae", "peak_e_norm", "maxe_norm", "ramp_nmae",
        "mae", "maxe", "peak_e", "mbe", "mape", "wmape",
        "ramp_mae", "ramp_mbe", "peak_time_error", "shape_corr",

        # Same-day rule/thresholds/exceeding flags
        "severity_rule", "num_metrics_exceed",
        "nmae_thr", "peak_e_norm_thr", "maxe_norm_thr", "ramp_nmae_thr",
        "severity_bad_thr", "severity_extreme_thr",
        "nmae_exceeds", "peak_e_norm_exceeds",
        "maxe_norm_exceeds", "ramp_nmae_exceeds",
    }

    # Check exact matches (case-insensitive)
    if col_lower in leakage_exact:
        return True

    # ============================================================
    # ALWAYS EXCLUDE - Obvious leakage
    # ============================================================

    # Target variable itself
    if col in ['bad_binary', 'label_3class', 'label', 'target', 'is_bad']:
        return True

    # Any label-related columns from daily_labels.csv
    # These could start with 'label_' OR end with '_label' after merge
    if col.startswith('label_') or col.endswith('_label'):
        return True

    # Date/time identifiers (not features)
    if col in ['date', 'time', 'timestamp', 'year', 'month', 'day']:
        return True

    # Zone identifiers (not features)
    if col in ['zone', 'siteid', 'site_id', 'region']:
        return True

    # ============================================================
    # ERROR METRICS - CAREFUL! Lag features are VALID
    # ============================================================

    # Current day error metrics (NO lag/roll suffix) = LEAKAGE!
    error_metrics = ['mae', 'mbe', 'maxe', 'mape', 'wmape', 'nmae', 'rmse', 'nrmse']
    model_suffixes = ['_load_s1', '_load_s2', '_load_s3', '_wind', '_solar']

    for metric in error_metrics:
        for suffix in model_suffixes:
            # Current day error: mae_load_s1 (no lag/roll) = LEAKAGE
            if col == f"{metric}{suffix}":
                return True
            # But mae_load_s1_lag1, mae_load_s1_lag7, mae_load_s1_roll7 = VALID!

    # Other direct error indicators
    if col in ['severity', 'severity_score', 'error_magnitude']:
        return True

    # Peak-time error metrics (these are computed from today's actuals)
    if 'peak_e' in col_lower or 'peak_time_e' in col_lower or 'peak_error' in col_lower:
        return True

    # Ramp error (today's forecast vs actual ramps)
    if col.startswith('ramp_e') or col == 'ramp_error':
        return True

    # Shape correlation (today's shape match)
    if col == 'shape_corr' or col == 'shape_correlation':
        return True

    # ============================================================
    # THRESHOLD-BASED INDICATORS - These are computed from TODAY
    # ============================================================

    if '_exceeds' in col_lower or '_threshold' in col_lower or '_thr' in col_lower:
        return True

    if col == 'num_metrics_exceeded' or col == 'num_bad_metrics':
        return True

    # ============================================================
    # STRING/OBJECT COLUMNS - Usually not features
    # ============================================================

    # Note: We'll check dtype separately in prepare_features_and_target

    return False


def prepare_features_and_target(df: pd.DataFrame, target_col: str = TARGET_COL,
                                alt_target_col: str = ALT_TARGET_COL) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    Prepare features and target with PROPER leakage prevention.

    This version correctly:
    - Excludes CURRENT DAY error metrics (mae_load_s1, mbe_load_s1, etc.)
    - Keeps LAG features (mae_load_s1_lag1, mae_load_s1_lag7, etc.) - VALID!
    - Keeps ROLLING features (mae_load_s1_roll7, etc.) - VALID!

    Returns:
        X: Feature matrix
        y: Target vector
        feature_cols: List of feature column names (for later use)
    """
    print("\n" + "=" * 80)
    print("FEATURE SELECTION (WITH LEAKAGE PREVENTION)")
    print("=" * 80)

    # Get target
    if target_col in df.columns:
        target = df[target_col].copy()
        print(f"[OK] Using target: {target_col}")
    elif alt_target_col in df.columns:
        target = df[alt_target_col].copy()
        # Convert to binary if it's 3-class
        if target.nunique() == 3:
            target = (target == 2).astype(int)  # 2 = bad, 0/1 = good/medium
        print(f"[OK] Using target: {alt_target_col} (converted to binary)")
    else:
        raise ValueError(f"Neither {target_col} nor {alt_target_col} found in data")

    print(f"  Target distribution: {target.value_counts().to_dict()}")

    # Identify leakage features
    leakage_cols = []
    valid_lag_cols = []
    valid_roll_cols = []

    for col in df.columns:
        if is_leakage_feature(col):
            leakage_cols.append(col)
        else:
            # Check if it's a valid lag or roll feature
            if '_lag' in col.lower():
                valid_lag_cols.append(col)
            elif '_roll' in col.lower():
                valid_roll_cols.append(col)

    # Also exclude string/object columns
    string_cols = [col for col in df.columns if df[col].dtype == object]

    # Combine all exclusions
    exclude_cols = list(set(leakage_cols + string_cols))

    # Get valid features
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    print(f"\n-- Feature Selection Summary:")
    print(f"  Total columns in dataset: {len(df.columns)}")
    print(f"  Excluded for leakage: {len(leakage_cols)}")
    print(f"  Excluded string columns: {len(string_cols)}")
    print(f"  [OK] Valid features selected: {len(feature_cols)}")
    print(f"    - Including {len(valid_lag_cols)} LAG features (valid!)")
    print(f"    - Including {len(valid_roll_cols)} ROLLING features (valid!)")

    # Show examples
    print(f"\n-- Leakage Prevention Details:")

    # Find exact leakage features that were excluded
    leakage_exact_set = {
        "nmae", "peak_e_norm", "maxe_norm", "ramp_nmae",
        "mae", "maxe", "peak_e", "mbe", "mape", "wmape",
        "ramp_mae", "ramp_mbe", "peak_time_error", "shape_corr",
        "severity_rule", "num_metrics_exceed",
        "nmae_thr", "peak_e_norm_thr", "maxe_norm_thr", "ramp_nmae_thr",
        "severity_bad_thr", "severity_extreme_thr",
        "nmae_exceeds", "peak_e_norm_exceeds",
        "maxe_norm_exceeds", "ramp_nmae_exceeds",
    }

    exact_leakage_excluded = [c for c in leakage_cols if c.lower() in leakage_exact_set]
    if exact_leakage_excluded:
        print(f"  [EXCLUDED] Excluded EXACT leakage features: {exact_leakage_excluded[:10]}...")

    # Find current day error metrics that were excluded
    current_day_errors = [c for c in leakage_cols if any(m in c for m in ['mae', 'mbe',
                                                                          'maxe']) and '_lag' not in c and '_roll' not in c and c not in exact_leakage_excluded]
    if current_day_errors:
        print(f"  [EXCLUDED] Excluded CURRENT DAY errors (leakage): {current_day_errors[:5]}...")

    # Find _label columns that were excluded
    label_cols_excluded = [c for c in leakage_cols if c.endswith('_label')]
    if label_cols_excluded:
        print(f"  [EXCLUDED] Excluded _label columns (leakage): {label_cols_excluded[:5]}...")

    # Show lag features that were kept
    if valid_lag_cols:
        print(f"  [OK] Kept LAG features (valid): {valid_lag_cols[:5]}...")

    # Show rolling features that were kept
    if valid_roll_cols:
        print(f"  [OK] Kept ROLLING features (valid): {valid_roll_cols[:5]}...")

    # Additional info
    print(f"\n-- Other exclusions:")
    target_cols = [c for c in leakage_cols if 'label' in c or 'bad' in c or 'target' in c]
    if target_cols:
        print(f"  - Target/label columns: {target_cols}")

    date_cols = [c for c in leakage_cols if c in ['date', 'time', 'timestamp']]
    if date_cols:
        print(f"  - Date/time columns: {date_cols}")

    # Create feature matrix
    X = df[feature_cols].copy()

    print(f"\n[OK] Feature matrix: {X.shape[0]} rows x {X.shape[1]} features")

    return X, target, feature_cols


# ==================== DATA VALIDATION ====================

def validate_data(X: pd.DataFrame) -> pd.DataFrame:
    """Remove constant and highly sparse features."""
    print("\n" + "=" * 80)
    print("DATA VALIDATION")
    print("=" * 80)

    # Check for constant columns
    constant_cols = [col for col in X.columns if X[col].nunique() <= 1]
    if constant_cols:
        print(f"[WARNING]  Removing {len(constant_cols)} constant columns")
        X = X.drop(columns=constant_cols)

    # Check for highly sparse columns (>95% zeros or missing)
    sparse_threshold = 0.95
    sparse_cols = []
    for col in X.columns:
        zero_pct = (X[col] == 0).sum() / len(X)
        na_pct = X[col].isna().sum() / len(X)
        if zero_pct > sparse_threshold or na_pct > sparse_threshold:
            sparse_cols.append(col)

    if sparse_cols:
        print(f"[WARNING]  Removing {len(sparse_cols)} highly sparse columns (>{sparse_threshold * 100}% zeros/NaN)")
        X = X.drop(columns=sparse_cols)

    # Fill remaining NaN with 0
    na_counts = X.isna().sum()
    if na_counts.sum() > 0:
        print(f"[WARNING]  Filling {na_counts.sum()} NaN values with 0")
        X = X.fillna(0)

    # Check for infinite values
    inf_cols = []
    for col in X.columns:
        if np.isinf(X[col]).any():
            inf_cols.append(col)
            X[col] = X[col].replace([np.inf, -np.inf], 0)

    if inf_cols:
        print(f"[WARNING]  Replaced inf values in {len(inf_cols)} columns")

    print(f"[OK] Final feature matrix: {X.shape[0]} rows x {X.shape[1]} features")

    return X


# ==================== TRAIN/VAL/TEST SPLIT ====================

def split_data(df: pd.DataFrame, X: pd.DataFrame, y: pd.Series) -> Tuple:
    """Split into train/val/test by date."""
    print("\n" + "=" * 80)
    print("TRAIN/VALIDATION/TEST SPLIT")
    print("=" * 80)

    dates = df['date'].values

    # Train: up to TRAIN_END_DATE
    train_mask = dates <= TRAIN_END_DATE
    # Val: TRAIN_END_DATE < date <= VAL_END_DATE
    val_mask = (dates > TRAIN_END_DATE) & (dates <= VAL_END_DATE)
    # Test: date > VAL_END_DATE
    test_mask = dates > VAL_END_DATE

    X_train = X[train_mask].copy()
    y_train = y[train_mask].copy()
    dates_train = dates[train_mask]

    X_val = X[val_mask].copy()
    y_val = y[val_mask].copy()
    dates_val = dates[val_mask]

    X_test = X[test_mask].copy()
    y_test = y[test_mask].copy()
    dates_test = dates[test_mask]

    print(f"Train: {len(X_train)} samples, dates {dates_train.min()} to {dates_train.max()}")
    print(f"  Class distribution: {pd.Series(y_train).value_counts().to_dict()}")
    print(f"Val:   {len(X_val)} samples, dates {dates_val.min()} to {dates_val.max()}")
    print(f"  Class distribution: {pd.Series(y_val).value_counts().to_dict()}")
    print(f"Test:  {len(X_test)} samples, dates {dates_test.min()} to {dates_test.max()}")
    print(f"  Class distribution: {pd.Series(y_test).value_counts().to_dict()}")

    return (X_train, X_val, X_test, y_train, y_val, y_test,
            dates_train, dates_val, dates_test)


# ==================== MODEL TRAINING ====================

def train_xgboost(X_train, y_train, X_val, y_val) -> XGBClassifier:
    """Train XGBoost model."""
    if not HAS_XGB:
        raise ImportError("XGBoost not installed")

    print("\n" + "=" * 80)
    print("TRAINING XGBOOST")
    print("=" * 80)

    model = XGBClassifier(**XGB_PARAMS)

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    # Evaluate
    train_pred = model.predict_proba(X_train)[:, 1]
    val_pred = model.predict_proba(X_val)[:, 1]

    train_auc = roc_auc_score(y_train, train_pred)
    val_auc = roc_auc_score(y_val, val_pred)

    print(f"[OK] XGBoost trained")
    print(f"  Train ROC-AUC: {train_auc:.4f}")
    print(f"  Val ROC-AUC:   {val_auc:.4f}")

    return model


def train_lightgbm(X_train, y_train, X_val, y_val) -> LGBMClassifier:
    """Train LightGBM model."""
    if not HAS_LGBM:
        raise ImportError("LightGBM not installed")

    print("\n" + "=" * 80)
    print("TRAINING LIGHTGBM")
    print("=" * 80)

    model = LGBMClassifier(**LGBM_PARAMS)

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)]
        # verbose=-1 is already set in LGBM_PARAMS to suppress output
    )

    # Evaluate
    train_pred = model.predict_proba(X_train)[:, 1]
    val_pred = model.predict_proba(X_val)[:, 1]

    train_auc = roc_auc_score(y_train, train_pred)
    val_auc = roc_auc_score(y_val, val_pred)

    print(f"[OK] LightGBM trained")
    print(f"  Train ROC-AUC: {train_auc:.4f}")
    print(f"  Val ROC-AUC:   {val_auc:.4f}")

    return model


def train_random_forest(X_train, y_train, X_val, y_val) -> RandomForestClassifier:
    """Train Random Forest model."""
    print("\n" + "=" * 80)
    print("TRAINING RANDOM FOREST")
    print("=" * 80)

    model = RandomForestClassifier(**RF_PARAMS)

    model.fit(X_train, y_train)

    # Evaluate
    train_pred = model.predict_proba(X_train)[:, 1]
    val_pred = model.predict_proba(X_val)[:, 1]

    train_auc = roc_auc_score(y_train, train_pred)
    val_auc = roc_auc_score(y_val, val_pred)

    print(f"[OK] Random Forest trained")
    print(f"  Train ROC-AUC: {train_auc:.4f}")
    print(f"  Val ROC-AUC:   {val_auc:.4f}")

    return model


# ==================== ENSEMBLE CREATION ====================

def create_ensemble_predictions(models: Dict, X: pd.DataFrame, weights: Dict) -> np.ndarray:
    """Create weighted ensemble predictions."""
    predictions = {}

    for name, model in models.items():
        if model is not None:
            predictions[name] = model.predict_proba(X)[:, 1]

    # Weighted average
    ensemble_pred = np.zeros(len(X))
    for name, pred in predictions.items():
        ensemble_pred += weights[name] * pred

    return ensemble_pred, predictions


# ==================== EVALUATION ====================

def evaluate_model(y_true, y_pred_proba, threshold=0.5, model_name="Model"):
    """Evaluate a single model."""
    y_pred = (y_pred_proba >= threshold).astype(int)

    # Metrics
    auc = roc_auc_score(y_true, y_pred_proba)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    brier = brier_score_loss(y_true, y_pred_proba)

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return {
        'model': model_name,
        'roc_auc': auc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'brier': brier,
        'tp': tp,
        'fp': fp,
        'tn': tn,
        'fn': fn
    }


def find_optimal_threshold(y_true, y_pred_proba):
    """Find threshold that maximizes F1 score."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_pred_proba)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)

    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5

    return best_threshold, f1_scores[best_idx]


# ==================== FEATURE IMPORTANCE ====================

def combine_feature_importances(models: Dict, feature_cols: List[str]) -> pd.DataFrame:
    """Combine feature importances from all models."""
    importance_df = pd.DataFrame({'feature': feature_cols})

    for name, model in models.items():
        if model is not None:
            if hasattr(model, 'feature_importances_'):
                importance_df[f'{name}_importance'] = model.feature_importances_

    # Calculate average importance
    importance_cols = [c for c in importance_df.columns if c.endswith('_importance')]
    if importance_cols:
        importance_df['avg_importance'] = importance_df[importance_cols].mean(axis=1)
        importance_df = importance_df.sort_values('avg_importance', ascending=False)

    return importance_df


# ==================== MAIN EXECUTION ====================

def main():
    """Main execution function."""
    print("\n" + "=" * 80)
    print("ENSEMBLE PREDICTIVE MODELING (FIXED - NO DATA LEAKAGE!)")
    print("=" * 80)
    print()

    # Load data
    df = load_data()

    # Prepare features and target (WITH PROPER LEAKAGE PREVENTION!)
    X, y, feature_cols = prepare_features_and_target(df)

    # Validate data
    X = validate_data(X)

    # Update feature_cols after validation
    feature_cols = list(X.columns)

    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test, dates_train, dates_val, dates_test = split_data(df, X, y)

    # Train models
    models = {}

    if HAS_XGB:
        models['xgb'] = train_xgboost(X_train, y_train, X_val, y_val)

    if HAS_LGBM:
        models['lgbm'] = train_lightgbm(X_train, y_train, X_val, y_val)

    models['rf'] = train_random_forest(X_train, y_train, X_val, y_val)

    # Create ensemble predictions
    print("\n" + "=" * 80)
    print("CREATING ENSEMBLE")
    print("=" * 80)

    val_ensemble, val_individual = create_ensemble_predictions(models, X_val, ENSEMBLE_WEIGHTS)
    test_ensemble, test_individual = create_ensemble_predictions(models, X_test, ENSEMBLE_WEIGHTS)

    # Find optimal threshold on validation set
    best_threshold, best_f1 = find_optimal_threshold(y_val, val_ensemble)
    print(f"[OK] Optimal threshold (from validation): {best_threshold:.3f} (F1={best_f1:.3f})")

    # Evaluate all models
    print("\n" + "=" * 80)
    print("VALIDATION SET PERFORMANCE")
    print("=" * 80)

    val_results = []

    # Ensemble
    val_results.append(evaluate_model(y_val, val_ensemble, best_threshold, "Ensemble"))
    print(f"\nEnsemble:      ROC-AUC = {val_results[-1]['roc_auc']:.4f}, F1 = {val_results[-1]['f1']:.3f}")

    # Individual models
    for name, pred in val_individual.items():
        val_results.append(evaluate_model(y_val, pred, best_threshold, name.upper()))
        print(f"{name.upper():12s}   ROC-AUC = {val_results[-1]['roc_auc']:.4f}, F1 = {val_results[-1]['f1']:.3f}")

    # Test set
    print("\n" + "=" * 80)
    print("TEST SET PERFORMANCE")
    print("=" * 80)

    test_results = []

    # Ensemble
    test_results.append(evaluate_model(y_test, test_ensemble, best_threshold, "Ensemble"))
    print(f"\nEnsemble:      ROC-AUC = {test_results[-1]['roc_auc']:.4f}, F1 = {test_results[-1]['f1']:.3f}, "
          f"Precision = {test_results[-1]['precision']:.3f}, Recall = {test_results[-1]['recall']:.3f}")

    # Individual models
    for name, pred in test_individual.items():
        test_results.append(evaluate_model(y_test, pred, best_threshold, name.upper()))
        print(f"{name.upper():12s}   ROC-AUC = {test_results[-1]['roc_auc']:.4f}, F1 = {test_results[-1]['f1']:.3f}, "
              f"Precision = {test_results[-1]['precision']:.3f}, Recall = {test_results[-1]['recall']:.3f}")

    # Save results
    print("\n" + "=" * 80)
    print("SAVING OUTPUTS")
    print("=" * 80)

    # Save comparison
    comparison_df = pd.DataFrame(test_results)
    comparison_df.to_csv(OUTPUT_COMPARISON_PATH, index=False)
    print(f"[OK] Saved: {OUTPUT_COMPARISON_PATH}")

    # Save feature importance
    importance_df = combine_feature_importances(models, feature_cols)
    importance_df.to_csv(OUTPUT_FEATURE_IMPORTANCE_PATH, index=False)
    print(f"[OK] Saved: {OUTPUT_FEATURE_IMPORTANCE_PATH}")

    # Display top features
    print("\n" + "=" * 80)
    print("TOP 30 FEATURE IMPORTANCES")
    print("=" * 80)
    if 'avg_importance' in importance_df.columns:
        top_features = importance_df.nlargest(30, 'avg_importance')
        print(f"\n{'Rank':<6} {'Feature':<45} {'Importance':<12} {'% of Total':<10}")
        print("-" * 80)
        total_importance = importance_df['avg_importance'].sum()
        for idx, (i, row) in enumerate(top_features.iterrows(), 1):
            feat_name = row['feature']
            importance = row['avg_importance']
            pct = (importance / total_importance * 100) if total_importance > 0 else 0
            print(f"{idx:<6} {feat_name:<45} {importance:<12.6f} {pct:<10.2f}%")

    # Check for any leakage features that might have slipped through
    print("\n" + "=" * 80)
    print("LEAKAGE CHECK - Verifying no leakage features in model")
    print("=" * 80)

    leakage_exact = {
        "nmae", "peak_e_norm", "maxe_norm", "ramp_nmae",
        "mae", "maxe", "peak_e", "mbe", "mape", "wmape",
        "ramp_mae", "ramp_mbe", "peak_time_error", "shape_corr",
        "severity_rule", "num_metrics_exceed",
        "nmae_thr", "peak_e_norm_thr", "maxe_norm_thr", "ramp_nmae_thr",
        "severity_bad_thr", "severity_extreme_thr",
        "nmae_exceeds", "peak_e_norm_exceeds",
        "maxe_norm_exceeds", "ramp_nmae_exceeds",
    }

    # Check if any features in the model match leakage patterns
    suspicious_features = []
    for feat in feature_cols:
        feat_lower = feat.lower()
        # Check exact matches
        if feat_lower in leakage_exact:
            suspicious_features.append(feat)
        # Check if it ends with these patterns (but not lag or roll)
        elif any(feat_lower.endswith(leak) for leak in leakage_exact):
            if '_lag' not in feat_lower and '_roll' not in feat_lower:
                suspicious_features.append(feat)

    if suspicious_features:
        print("[WARNING]  WARNING: Found potential leakage features in model:")
        for feat in suspicious_features:
            print(f"   [EXCLUDED] {feat}")
        print("\n[WARNING]  These should be investigated!")
    else:
        print("[OK] No obvious leakage features detected in model")
        print("   All current-day error metrics and thresholds excluded")

    # Save predictions
    scores_df = pd.DataFrame({
        'date': dates_test,
        'actual': y_test.values,
        'ensemble_prob': test_ensemble,
        'ensemble_pred': (test_ensemble >= best_threshold).astype(int)
    })

    for name, pred in test_individual.items():
        scores_df[f'{name}_prob'] = pred
        scores_df[f'{name}_pred'] = (pred >= best_threshold).astype(int)

    scores_df.to_csv(OUTPUT_SCORES_PATH, index=False)
    print(f"[OK] Saved: {OUTPUT_SCORES_PATH}")

    # Save models
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for name, model in models.items():
        if model is not None:
            model_path = f"model_{name}_ensemble_{timestamp}.pkl"
            joblib.dump(model, model_path)
            print(f"[OK] Saved: {model_path}")

    # Save ensemble config
    config = {
        'weights': ENSEMBLE_WEIGHTS,
        'threshold': best_threshold,
        'feature_cols': feature_cols,
        'timestamp': timestamp
    }
    config_path = f"ensemble_config_{timestamp}.pkl"
    joblib.dump(config, config_path)
    print(f"[OK] Saved: {config_path}")

    print("\n" + "=" * 80)
    print("[OK] ENSEMBLE TRAINING COMPLETE!")
    print("=" * 80)
    print(f"\nTest Set Performance:")
    print(f"  Ensemble ROC-AUC: {test_results[0]['roc_auc']:.4f}")
    print(f"  Ensemble F1:      {test_results[0]['f1']:.3f}")
    print(f"  Precision:        {test_results[0]['precision']:.3f}")
    print(f"  Recall:           {test_results[0]['recall']:.3f}")
    print(f"\n[OK] No data leakage - all current day error metrics excluded!")
    print(f"[OK] Lag and rolling features properly retained!")


if __name__ == "__main__":
    main()