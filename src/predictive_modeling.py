"""
predictive_modeling.py


Train a supervised model to predict bad forecast days.


- Fixed index misalignment after filtering (critical bug)
- Added robust NaN handling with fallback strategies
- Added validation checks before training
- Improved median imputation with safety checks
- Added optimal threshold tuning on validation set
- Better column name normalization
- Added model serialization
- Improved class imbalance handling
- Added feature importance export
- Better warning filtering
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_fscore_support,
    brier_score_loss,
    precision_recall_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Filter specific warnings only
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# Optional gradient boosting libraries
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

# ---------------- CONFIG ---------------- #

FEATURES_PATH = "daily_risk_features.csv"
LABELS_PATH = "daily_labels.csv"
OUTPUT_SCORES_PATH = "daily_risk_scores.csv"
OUTPUT_MODEL_PATH = "trained_model.pkl"
OUTPUT_FEATURE_IMPORTANCE_PATH = "feature_importance.csv"

TARGET_COL = "bad_binary"  # preferred binary bad-day target
ALT_TARGET_COL = "label_3class"  # optional multi-class target

# choose model: "logreg", "rf", "gb", "xgb", or "lgbm"
MODEL_TYPE = "xgb"

# if True and supported by your installation, use GPU for xgb / lgbm
USE_GPU = False

# Whether to tune classification threshold on validation set
TUNE_THRESHOLD = True

# Whether to save trained model
SAVE_MODEL = True

RANDOM_STATE = 42
TEST_SIZE = 0.2  # fraction of data for test (last portion in time)
VAL_SIZE = 0.2  # fraction of remaining data for validation


# ---------------- DATA LOADING & MERGE ---------------- #

def _unify_label_column(df: pd.DataFrame, base: str) -> pd.DataFrame:
    """
    If we have base_x/base_y from a merge (e.g. bad_binary_x, bad_binary_y),
    create a single 'base' column and drop the suffixed ones.

    Preference: _y (from labels_df) over _x (from features).
    """
    c_x = f"{base}_x"
    c_y = f"{base}_y"

    if base in df.columns:
        return df

    has_x = c_x in df.columns
    has_y = c_y in df.columns

    if has_x or has_y:
        if has_y and has_x:
            df[base] = df[c_y].combine_first(df[c_x])
            df = df.drop(columns=[c_x, c_y])
        elif has_y:
            df[base] = df[c_y]
            df = df.drop(columns=[c_y])
        elif has_x:
            df[base] = df[c_x]
            df = df.drop(columns=[c_x])
    return df


def load_and_merge(features_path: str, labels_path: str) -> pd.DataFrame:
    """
    Load daily_risk_features + daily_labels and merge on 'date'.
    IMPROVED: Better column name normalization.
    """
    feats = pd.read_csv(features_path)
    labs = pd.read_csv(labels_path)

    # Normalize column names: strip spaces and lowercase
    feats.columns = feats.columns.str.strip().str.lower()
    labs.columns = labs.columns.str.strip().str.lower()

    # Ensure 'date' column exists
    if "date" not in feats.columns:
        date_like = [c for c in feats.columns if "date" in c.lower() and c != "date_dt"]
        if date_like:
            feats = feats.rename(columns={date_like[0]: "date"})

    if "date" not in labs.columns:
        date_like = [c for c in labs.columns if "date" in c.lower() and c != "date_dt"]
        if date_like:
            labs = labs.rename(columns={date_like[0]: "date"})

    # Normalize target column names
    rename_map = {}
    target_lower = TARGET_COL.lower()
    alt_target_lower = ALT_TARGET_COL.lower()

    for c in labs.columns:
        if c.lower() == target_lower and c != TARGET_COL.lower():
            rename_map[c] = TARGET_COL.lower()
        if c.lower() == alt_target_lower and c != ALT_TARGET_COL.lower():
            rename_map[c] = ALT_TARGET_COL.lower()

    if rename_map:
        labs = labs.rename(columns=rename_map)

    if "date" not in feats.columns or "date" not in labs.columns:
        raise KeyError(
            f"'date' column not found in one of the inputs.\n"
            f"Features columns: {feats.columns.tolist()}\n"
            f"Labels columns:   {labs.columns.tolist()}"
        )

    # Only keep label columns we care about (if present)
    label_cols = ["date"]
    target_lower = TARGET_COL.lower()
    alt_target_lower = ALT_TARGET_COL.lower()

    if target_lower in labs.columns:
        label_cols.append(target_lower)
    if alt_target_lower in labs.columns:
        label_cols.append(alt_target_lower)

    print("Label columns in daily_labels.csv:", labs.columns.tolist())
    labs_target = labs[label_cols].copy()

    # Merge on date
    df = feats.merge(labs_target, on="date", how="inner")

    # Unify bad_binary_x/y and label_3class_x/y if they exist
    df = _unify_label_column(df, target_lower)
    df = _unify_label_column(df, alt_target_lower)

    print(
        "Columns present after merge (label-related):",
        [c for c in df.columns if "bad_binary" in c or "label_3class" in c or c == "date"],
    )

    # Build a proper datetime column if available, else construct from date
    if "date_dt" in df.columns:
        df["date_dt"] = pd.to_datetime(df["date_dt"], errors='coerce')
    else:
        df["date_dt"] = pd.to_datetime(df["date"].astype(str), format='%Y%m%d', errors='coerce')

    # Remove rows with invalid dates
    df = df[df["date_dt"].notna()]
    df = df.sort_values("date_dt").reset_index(drop=True)

    return df


# ---------------- FEATURE SELECTION & CLEANING ---------------- #

def select_feature_columns(df: pd.DataFrame) -> List[str]:
    """
    Choose feature columns from daily_risk_features.

    We EXCLUDE:
      - Identifiers: date, date_dt
      - Target columns: bad_binary, label_3class
      - Same-day performance metrics and rule/threshold fields that define the label.
      - Duplicate features (keep _y version, drop _x)
      - Highly correlated redundant features
    """
    # Columns that are pure leakage for risk prediction (same-day performance & rules)
    leakage_exact = {
        # same-day error metrics
        "nmae", "peak_e_norm", "maxe_norm", "ramp_nmae",
        "mae", "maxe", "peak_e", "mbe", "mape", "wmape",
        "ramp_mae", "ramp_mbe", "peak_time_error", "shape_corr",

        # same-day rule / thresholds / exceeding flags
        "severity_rule", "num_metrics_exceed",
        "nmae_thr", "peak_e_norm_thr", "maxe_norm_thr", "ramp_nmae_thr",
        "severity_bad_thr", "severity_extreme_thr",
        "nmae_exceeds", "peak_e_norm_exceeds",
        "maxe_norm_exceeds", "ramp_nmae_exceeds",
    }

    target_lower = TARGET_COL.lower()
    alt_target_lower = ALT_TARGET_COL.lower()

    # Duplicate features from merge (keep _y version, drop _x)
    duplicate_x_features = {'dow_x', 'month_x', 'is_business_day_x'}

    # Highly correlated features to drop (keep the more informative one)
    high_correlation_drops = {
        'month_y',  # Keep 'month' (canonical)
        'is_holiday_swt',  # Keep 'is_holiday'
        'apparent_temp',  # Keep 'heat_index' (more sophisticated)
        'consecutive_dry_days',  # Keep 'days_since_rain'
        'peak_load',  # Keep 'load_max'
        'mae_load_s1_lag1',  # Keep 'mae_lag1'
        'temp_percentile_in_month',  # Keep 'temp_dev_from_norm'
        'solar_percentile_in_month',  # Keep 'solar_dev_from_norm'
        'hdd',  # Keep 'cdd' + 'temp_mean'
        'temp_cv_7d',  # Keep 'temp_volatility_7d'
        'is_business_day_y',  # Keep 'is_weekend'
        'wind_chill_effect',  # Keep 'wind_chill' (proper formula)
        'load_mean_roll7',  # Keep 'load_mean_roll30'
    }

    # Core columns to always exclude
    exclude_exact = {
                        "date", "date_dt",
                        target_lower, alt_target_lower,
                    } | leakage_exact | duplicate_x_features | high_correlation_drops

    # If there are any leftover *_y or *_x for labels, exclude them too
    leak_suffixes = ("_x", "_y")

    def is_leak_column(col: str) -> bool:
        base = col.strip()
        if base in leakage_exact:
            return True
        if any(base.startswith(f"{target_lower}{s}") for s in leak_suffixes):
            return True
        if any(base.startswith(f"{alt_target_lower}{s}") for s in leak_suffixes):
            return True
        return False

    feature_cols: List[str] = []
    excluded_cols: List[str] = []

    for c in df.columns:
        if c in exclude_exact:
            excluded_cols.append(c)
            continue
        if is_leak_column(c):
            excluded_cols.append(c)
            continue
        # Only numeric features
        if pd.api.types.is_numeric_dtype(df[c]):
            feature_cols.append(c)

    print(f"Feature selection: {len(feature_cols)} features selected, {len(excluded_cols)} excluded")
    print(f"  - Duplicate _x features removed: {len(duplicate_x_features)}")
    print(f"  - High correlation features removed: {len(high_correlation_drops)}")
    print(f"Excluded columns for leakage prevention: {sorted(set(excluded_cols))[:20]}...")  # Show first 20

    return feature_cols


def validate_features(X: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean feature matrix before modeling."""
    # Check for infinite values
    inf_mask = np.isinf(X.values)
    if inf_mask.any():
        inf_cols = X.columns[np.isinf(X).any()].tolist()
        print(f"Warning: Infinite values found in {len(inf_cols)} columns, replacing with NaN")
        X = X.replace([np.inf, -np.inf], np.nan)

    # Check for constant columns
    const_cols = X.columns[X.nunique() <= 1].tolist()
    if const_cols:
        print(f"Warning: Dropping {len(const_cols)} constant columns: {const_cols[:10]}...")
        X = X.drop(columns=const_cols)

    return X


def prepare_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Prepare X (features), y (binary target), and dates.
    FIXED: Reset indices after filtering to prevent misalignment.
    """
    feature_cols = select_feature_columns(df)

    target_lower = TARGET_COL.lower()
    alt_target_lower = ALT_TARGET_COL.lower()

    # ---- Build target y ---- #
    if target_lower in df.columns:
        print(f"Using target column: {target_lower}")
        y = df[target_lower].astype(float)
    elif alt_target_lower in df.columns:
        print(f"Target '{target_lower}' not found, deriving from '{alt_target_lower}' > 0")
        y = (df[alt_target_lower] > 0).astype(float)
    else:
        print("Available columns in merged df:", df.columns.tolist())
        raise KeyError(
            f"Neither '{target_lower}' nor '{alt_target_lower}' found in merged dataframe."
        )

    X = df[feature_cols].copy()
    dates = df["date_dt"].copy()

    # Drop rows with missing target
    mask = y.notna()
    X = X[mask].reset_index(drop=True)  # FIXED: Reset index
    y = y[mask].reset_index(drop=True)  # FIXED: Reset index
    dates = dates[mask].reset_index(drop=True)  # FIXED: Reset index

    print(f"After filtering: {len(X)} samples")

    # Validate features
    X = validate_features(X)

    # IMPROVED: Fill missing features with robust strategy
    if X.empty:
        raise ValueError("No valid samples after filtering")

    # Special handling for rain_max_hourly (fill with 0, not median)
    # Physically meaningful: if there's no rain, max hourly rain is 0
    if 'rain_max_hourly' in X.columns:
        rain_nan_count = X['rain_max_hourly'].isna().sum()
        if rain_nan_count > 0:
            print(f"  Filling {rain_nan_count} NaN values in rain_max_hourly with 0 (no rain)")
            X['rain_max_hourly'] = X['rain_max_hourly'].fillna(0)

    # Strategy: median for each column, then 0 for any remaining NaNs
    medians = X.median(numeric_only=True)
    X = X.fillna(medians)

    # Check for columns that are still all-NaN
    remaining_nan_cols = X.columns[X.isna().all()].tolist()
    if remaining_nan_cols:
        print(f"Warning: Dropping {len(remaining_nan_cols)} all-NaN columns after imputation")
        X = X.drop(columns=remaining_nan_cols)

    # Fill any remaining NaNs with 0
    if X.isna().any().any():
        print(f"Warning: Filling {X.isna().sum().sum()} remaining NaN values with 0")
        X = X.fillna(0)

    print(f"Final feature matrix: {X.shape}")

    return X, y, dates


# ---------------- TIME-BASED SPLIT ---------------- #

@dataclass
class SplitData:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    dates_train: pd.Series
    dates_val: pd.Series
    dates_test: pd.Series


def time_based_split(X: pd.DataFrame, y: pd.Series, dates: pd.Series) -> SplitData:
    """
    Split chronologically into train / val / test.
    Data is already sorted by date_dt and indices are sequential.
    """
    n = len(X)
    n_test = int(n * TEST_SIZE)
    n_trainval = n - n_test
    n_val = int(n_trainval * VAL_SIZE)
    n_train = n_trainval - n_val

    X_train = X.iloc[:n_train]
    y_train = y.iloc[:n_train]
    dates_train = dates.iloc[:n_train]

    X_val = X.iloc[n_train:n_train + n_val]
    y_val = y.iloc[n_train:n_train + n_val]
    dates_val = dates.iloc[n_train:n_train + n_val]

    X_test = X.iloc[n_train + n_val:]
    y_test = y.iloc[n_train + n_val:]
    dates_test = dates.iloc[n_train + n_val:]

    print(f"\nData split:")
    print(f"  Total samples: {n}")
    print(f"  Train: {len(X_train)} ({len(X_train) / n * 100:.1f}%)")
    print(f"  Val:   {len(X_val)} ({len(X_val) / n * 100:.1f}%)")
    print(f"  Test:  {len(X_test)} ({len(X_test) / n * 100:.1f}%)")

    return SplitData(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        dates_train=dates_train,
        dates_val=dates_val,
        dates_test=dates_test,
    )


# ---------------- MODEL FACTORY ---------------- #

def build_model(model_type: str, n_features: int, pos_weight: float = 1.0):
    """
    Build a sklearn-like model.
    """
    if model_type == "logreg":
        clf = LogisticRegression(
            penalty="l2",
            C=1.0,
            max_iter=1000,
            solver="lbfgs",
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", clf),
        ])

    elif model_type == "rf":
        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=5,
            min_samples_leaf=2,
            n_jobs=-1,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
        model = clf

    elif model_type == "gb":
        clf = GradientBoostingClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            random_state=RANDOM_STATE,
        )
        model = clf

    elif model_type == "xgb":
        if XGBClassifier is None:
            raise ImportError("xgboost is not installed. Run: pip install xgboost")

        xgb_params = dict(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            reg_lambda=1.0,
            reg_alpha=0.0,
            scale_pos_weight=pos_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        if USE_GPU:
            xgb_params.update(
                tree_method="gpu_hist",
                predictor="gpu_predictor",
            )

        clf = XGBClassifier(**xgb_params)
        model = clf

    elif model_type == "lgbm":
        if LGBMClassifier is None:
            raise ImportError("lightgbm is not installed. Run: pip install lightgbm")

        lgbm_params = dict(
            n_estimators=600,
            learning_rate=0.05,
            max_depth=-1,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary",
            reg_lambda=1.0,
            scale_pos_weight=pos_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
        if USE_GPU:
            lgbm_params.update(device_type="gpu")

        clf = LGBMClassifier(**lgbm_params)
        model = clf

    else:
        raise ValueError(f"Unknown MODEL_TYPE: {model_type}")

    return model


# ---------------- THRESHOLD TUNING ---------------- #

def find_optimal_threshold(y_true, y_prob, metric='f1'):
    """
    Find optimal classification threshold based on validation set.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)

    # Calculate F1 for each threshold
    with np.errstate(divide='ignore', invalid='ignore'):
        f1_scores = 2 * (precision * recall) / (precision + recall)
        f1_scores = np.nan_to_num(f1_scores, 0)

    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5

    print(f"\nOptimal threshold: {optimal_threshold:.3f} (F1={f1_scores[optimal_idx]:.3f})")
    return optimal_threshold


# ---------------- EVALUATION ---------------- #

def evaluate_model(model, X, y_true, split_name: str, threshold: float = 0.5) -> dict:
    """
    Evaluate model and print metrics.
    IMPROVED: Uses custom threshold instead of hardcoded 0.5.
    """
    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    roc = roc_auc_score(y_true, y_prob)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    brier = brier_score_loss(y_true, y_prob)

    print(f"\n=== {split_name} Metrics (threshold={threshold:.3f}) ===")
    print(f"ROC-AUC:   {roc:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1:        {f1:.3f}")
    print(f"Brier:     {brier:.3f}")
    print("Confusion matrix (rows=true, cols=pred):")
    print(cm)
    print("Classification report:")
    print(classification_report(y_true, y_pred, digits=3, zero_division=0))

    return {
        "roc_auc": roc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "brier": brier,
        "threshold": threshold,
    }


def print_feature_importance(model, feature_names: List[str]):
    """Print top contributing features."""
    print("\n=== Top 30 Features ===")

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        order = np.argsort(importances)[::-1]
        for idx in order[:30]:
            print(f"{feature_names[idx]:40s}  {importances[idx]:.4f}")

    elif isinstance(model, Pipeline) and hasattr(model.named_steps["clf"], "coef_"):
        clf = model.named_steps["clf"]
        coefs = clf.coef_[0]
        order = np.argsort(np.abs(coefs))[::-1]
        for idx in order[:30]:
            print(f"{feature_names[idx]:40s}  {coefs[idx]:+.4f}")
    else:
        print("Model does not expose feature importance / coefficients.")


def export_feature_importance(model, feature_names: List[str], output_path: str):
    """Export feature importance to CSV."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        df_imp = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        df_imp.to_csv(output_path, index=False)
        print(f"\nFeature importance saved to {output_path}")
    elif isinstance(model, Pipeline) and hasattr(model.named_steps["clf"], "coef_"):
        clf = model.named_steps["clf"]
        coefs = clf.coef_[0]
        df_imp = pd.DataFrame({
            'feature': feature_names,
            'coefficient': coefs,
            'abs_coefficient': np.abs(coefs)
        }).sort_values('abs_coefficient', ascending=False)
        df_imp.to_csv(output_path, index=False)
        print(f"\nFeature coefficients saved to {output_path}")


# ---------------- MAIN ---------------- #

def main():
    # 1. Load and merge
    print("Loading data...")
    df = load_and_merge(FEATURES_PATH, LABELS_PATH)

    # 2. Prepare X, y, dates
    print("\nPreparing features and target...")
    X, y, dates = prepare_xy(df)
    feature_names = X.columns.tolist()

    # 3. Time-based split
    split = time_based_split(X, y, dates)

    # 4. Validate training set
    n_pos = split.y_train.sum()
    n_neg = len(split.y_train) - n_pos

    if len(split.X_train) < 10:
        raise ValueError(f"Training set too small: {len(split.X_train)} samples")

    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"Training set has only one class: pos={n_pos}, neg={n_neg}")

    pos_weight = (n_neg / n_pos) if n_pos > 0 else 1.0
    print(f"\nClass balance (train): positives={n_pos}, negatives={n_neg}, pos_weight={pos_weight:.2f}")

    # 5. Build model
    print(f"\nBuilding {MODEL_TYPE} model...")
    model = build_model(MODEL_TYPE, X.shape[1], pos_weight=pos_weight)

    # 6. Fit model
    print(f"Training model...")
    # Train without early stopping for maximum compatibility across versions
    # The n_estimators are set conservatively to avoid overfitting
    model.fit(split.X_train, split.y_train)

    print("Training complete!")

    # 7. Find optimal threshold on validation set
    if TUNE_THRESHOLD:
        y_val_prob = model.predict_proba(split.X_val)[:, 1]
        optimal_threshold = find_optimal_threshold(split.y_val, y_val_prob)
    else:
        optimal_threshold = 0.5

    # 8. Evaluate on val and test with optimal threshold
    _ = evaluate_model(model, split.X_val, split.y_val, "Validation", threshold=optimal_threshold)
    test_metrics = evaluate_model(model, split.X_test, split.y_test, "Test", threshold=optimal_threshold)

    # 9. Print and export feature importance
    print_feature_importance(model, feature_names)
    export_feature_importance(model, feature_names, OUTPUT_FEATURE_IMPORTANCE_PATH)

    # 10. Export risk scores (probabilities)
    def make_scores_df(X_part, y_part, dates_part, split_name: str) -> pd.DataFrame:
        probs = model.predict_proba(X_part)[:, 1]
        return pd.DataFrame({
            "date": dates_part.dt.strftime("%Y%m%d").astype(int).values,
            "y_true": y_part.values,
            "risk_score": probs,
            "split": split_name,
        })

    df_scores_train = make_scores_df(split.X_train, split.y_train, split.dates_train, "train")
    df_scores_val = make_scores_df(split.X_val, split.y_val, split.dates_val, "val")
    df_scores_test = make_scores_df(split.X_test, split.y_test, split.dates_test, "test")

    df_scores = pd.concat([df_scores_train, df_scores_val, df_scores_test], axis=0)
    df_scores.to_csv(OUTPUT_SCORES_PATH, index=False)
    print(f"\nRisk scores written to {OUTPUT_SCORES_PATH}")

    # 11. Save trained model
    if SAVE_MODEL:
        timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M')
        model_path = f"model_{MODEL_TYPE}_{timestamp}.pkl"
        joblib.dump({
            'model': model,
            'feature_names': feature_names,
            'threshold': optimal_threshold,
            'test_metrics': test_metrics,
            'model_type': MODEL_TYPE,
        }, model_path)
        print(f"Model saved to {model_path}")

    print("\n" + "=" * 60)
    print("MODELING COMPLETE")
    print("=" * 60)
    print(f"Test ROC-AUC: {test_metrics['roc_auc']:.3f}")
    print(f"Test F1:      {test_metrics['f1']:.3f}")
    print(f"Threshold:    {optimal_threshold:.3f}")


if __name__ == "__main__":
    main()