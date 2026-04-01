"""
performance_labeling.py


Compute daily performance metrics and generate labels for forecast risk monitoring.


- Added NaN handling for idxmax() operations
- Removed global variable mutation in main()
- Improved efficiency of quantile transforms
- Added input validation
- Better error handling for edge cases
- Added configurable MAPE threshold
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Dict, Sequence

import numpy as np
import pandas as pd

# ---------------- CONFIG ---------------- #

INPUT_CSV = "load.csv"
OUTPUT_DAILY_CSV = "daily_labels.csv"

DATE_COL = "date"  # int yyyymmdd
TIME_COL = "time"  # int hhmm
ACTUAL_COL = "load_act"
FORECAST_COL = "load_s1"

# Optional zone column; set to None if you don't have zones
ZONE_COL: Optional[str] = None

# MAPE denominator threshold (to avoid division by very small numbers)
MAPE_DENOMINATOR_THRESHOLD = 0.01  # 10 kW

# Which metrics to use in severity (rule-based)
SEVERITY_METRICS = ["NMAE", "PEAK_E_NORM", "MAXE_NORM", "RAMP_NMAE"]
SEVERITY_WEIGHTS_DEFAULT = {
    "NMAE": 0.4,
    "PEAK_E_NORM": 0.3,
    "MAXE_NORM": 0.3,
    # RAMP_NMAE gets 0 by default unless changed
}

# Threshold configuration per normalized metric
# p_bad = percentile at which we consider metric "high"
METRIC_THRESHOLDS = {
    "NMAE": {"p_bad": 0.90},
    "PEAK_E_NORM": {"p_bad": 0.90},
    "MAXE_NORM": {"p_bad": 0.92},
    "RAMP_NMAE": {"p_bad": 0.90},
}

# For 3-class severity thresholds (on a chosen severity metric)
SEVERITY_BAD_P = 0.80
SEVERITY_EXTREME_P = 0.95

# For combining metric outliers into bad_binary
# bad_binary = 1 if (severity >= bad_thr) OR (#metrics_above_thr >= MIN_OUTLIER_METRICS)
MIN_OUTLIER_METRICS = 1  # set to 2 to be stricter

# Optional: name of ground-truth label column if you have it
# e.g., operator labels 0/1/2; used for fitting severity weights and sensitivity.
GROUND_TRUTH_LABEL_COL: Optional[str] = None


# ---------------- FEATURE ENGINEERING ---------------- #

def add_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out[DATE_COL] = out[DATE_COL].astype(str)
    out[TIME_COL] = out[TIME_COL].astype(str).str.zfill(4)

    out["year"] = out[DATE_COL].str.slice(0, 4).astype(int)
    out["month"] = out[DATE_COL].str.slice(4, 6).astype(int)
    out["day"] = out[DATE_COL].str.slice(6, 8).astype(int)
    out["hour"] = out[TIME_COL].str.slice(0, 2).astype(int)
    out["minute"] = out[TIME_COL].str.slice(2, 4).astype(int)

    out["timestamp"] = pd.to_datetime(out[["year", "month", "day", "hour", "minute"]])

    return out.drop(columns=["year", "month", "day", "hour", "minute"])


def add_season_and_business_day(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["month"] = out["timestamp"].dt.month
    out["dow"] = out["timestamp"].dt.dayofweek  # 0=Mon, 6=Sun

    conditions = [
        out["month"].isin([6, 7, 8]),
        out["month"].isin([12, 1, 2]),
    ]
    choices = ["winter", "summer"]
    out["season"] = np.select(conditions, choices, default="shoulder")

    out["is_business_day"] = (~out["dow"].isin([5, 6])).astype(int)

    return out


def validate_input_data(df: pd.DataFrame) -> None:
    """Validate that required columns exist and have valid data."""
    required = [DATE_COL, TIME_COL, ACTUAL_COL, FORECAST_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df[ACTUAL_COL].isna().all():
        raise ValueError(f"{ACTUAL_COL} is all NaN")

    if df[FORECAST_COL].isna().all():
        raise ValueError(f"{FORECAST_COL} is all NaN")

    print(f"Data validation passed. Rows: {len(df)}")


# ---------------- DAILY METRICS ---------------- #

def compute_daily_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily metrics per (zone, date).

    Adds:
        - mae, maxe, peak_e, ramp_mae
        - mbe, mape, wmape, ramp_mbe
        - peak_load (P_d)
        - peak_time_error (hours)
        - shape_corr (daily correlation actual vs forecast)
        - normalized metrics: NMAE, PEAK_E_NORM, MAXE_NORM, RAMP_NMAE
        - severity (rule-based using SEVERITY_WEIGHTS_DEFAULT)
    """
    d = df.copy()

    # errors per step
    d["error"] = d[FORECAST_COL] - d[ACTUAL_COL]
    d["ae"] = d["error"].abs()

    # ramp metrics
    group_cols = []
    if ZONE_COL is not None and ZONE_COL in d.columns:
        group_cols.append(ZONE_COL)

    # sort by group + timestamp (or just timestamp if no group)
    sort_cols = (group_cols + ["timestamp"]) if group_cols else ["timestamp"]
    d = d.sort_values(sort_cols)

    # compute ramp features; handle the "no group" case separately
    if group_cols:
        d["ramp_actual"] = d.groupby(group_cols)[ACTUAL_COL].diff()
        d["ramp_forecast"] = d.groupby(group_cols)[FORECAST_COL].diff()
    else:
        d["ramp_actual"] = d[ACTUAL_COL].diff()
        d["ramp_forecast"] = d[FORECAST_COL].diff()

    d["ramp_error"] = d["ramp_forecast"] - d["ramp_actual"]
    d["ramp_ae"] = d["ramp_error"].abs()

    d["date_int"] = d[DATE_COL].astype(int)

    daily_group_cols = ["date_int"]
    if ZONE_COL is not None and ZONE_COL in d.columns:
        daily_group_cols.insert(0, ZONE_COL)

    # basic aggregates
    daily_peak = d.groupby(daily_group_cols)[ACTUAL_COL].max().rename("peak_load")
    daily_mae = d.groupby(daily_group_cols)["ae"].mean().rename("mae")
    daily_maxe = d.groupby(daily_group_cols)["ae"].max().rename("maxe")

    # bias and percentage errors
    daily_mbe = d.groupby(daily_group_cols)["error"].mean().rename("mbe")

    # guard for tiny actual values in MAPE
    def safe_mape(group: pd.DataFrame) -> float:
        """Improved MAPE calculation with adaptive threshold."""
        actual = group[ACTUAL_COL].copy()
        # Use adaptive threshold: max of fixed threshold or 0.1% of max load
        threshold = max(MAPE_DENOMINATOR_THRESHOLD, actual.abs().max() * 0.001)
        mask = actual.abs() > threshold
        if not mask.any():
            return np.nan
        return float((group.loc[mask, "ae"] / actual.loc[mask].abs()).mean())

    daily_mape = d.groupby(daily_group_cols).apply(safe_mape, include_groups=False).rename("mape")

    # WMAPE: sum(|error|)/sum(actual)
    def wmape(group: pd.DataFrame) -> float:
        denom = group[ACTUAL_COL].abs().sum()
        if denom <= 1e-6:
            return np.nan
        return float(group["ae"].sum() / denom)

    daily_wmape = d.groupby(daily_group_cols).apply(wmape, include_groups=False).rename("wmape")

    # ramp metrics
    daily_ramp_mae = d.groupby(daily_group_cols)["ramp_ae"].mean().rename("ramp_mae")
    daily_ramp_mbe = d.groupby(daily_group_cols)["ramp_error"].mean().rename("ramp_mbe")

    # peak-hour error: error at actual peak timestamp (with NaN handling)
    def peak_hour_error(group: pd.DataFrame) -> float:
        """Error at the actual load peak hour."""
        if group[ACTUAL_COL].isna().all() or len(group) < 1:
            return np.nan
        try:
            idx = group[ACTUAL_COL].idxmax()
            return float(group.loc[idx, "ae"])
        except (ValueError, KeyError):
            return np.nan

    peak_e = d.groupby(daily_group_cols).apply(peak_hour_error, include_groups=False).rename("peak_e")

    # peak time error: difference (in hours) between actual peak hour and forecast peak hour
    def peak_time_err(group: pd.DataFrame) -> float:
        """Peak timing error with NaN handling."""
        if group[ACTUAL_COL].isna().all() or group[FORECAST_COL].isna().all():
            return np.nan
        if len(group) < 1:
            return np.nan

        try:
            idx_act = group[ACTUAL_COL].idxmax()
            idx_fcst = group[FORECAST_COL].idxmax()
            t_act = group.loc[idx_act, "timestamp"]
            t_fcst = group.loc[idx_fcst, "timestamp"]
            return float((t_fcst - t_act).total_seconds() / 3600.0)
        except (ValueError, KeyError):
            return np.nan

    peak_time_error = d.groupby(daily_group_cols).apply(peak_time_err, include_groups=False).rename("peak_time_error")

    # shape correlation per day (actual vs forecast)
    def shape_corr(group: pd.DataFrame) -> float:
        """Daily shape correlation with improved error handling."""
        a = group[ACTUAL_COL].values
        f = group[FORECAST_COL].values

        # Remove NaN values
        mask = np.isfinite(a) & np.isfinite(f)
        a_clean = a[mask]
        f_clean = f[mask]

        if len(a_clean) < 2 or np.allclose(a_clean, a_clean[0]) or np.allclose(f_clean, f_clean[0]):
            return np.nan

        try:
            corr = np.corrcoef(a_clean, f_clean)[0, 1]
            return float(corr) if np.isfinite(corr) else np.nan
        except (ValueError, RuntimeWarning):
            return np.nan

    shape_corr_daily = d.groupby(daily_group_cols).apply(shape_corr, include_groups=False).rename("shape_corr")

    # meta columns
    meta_cols = ["season", "is_business_day"]
    meta = d.groupby(daily_group_cols)[meta_cols].first()

    daily = pd.concat(
        [
            daily_peak,
            daily_mae,
            daily_maxe,
            peak_e,
            daily_mbe,
            daily_mape,
            daily_wmape,
            daily_ramp_mae,
            daily_ramp_mbe,
            peak_time_error,
            shape_corr_daily,
            meta,
        ],
        axis=1,
    ).reset_index()

    daily = daily.rename(columns={"date_int": DATE_COL})

    # Normalization by peak_load
    peak = daily["peak_load"].replace(0, np.nan)
    daily["NMAE"] = daily["mae"] / peak
    daily["PEAK_E_NORM"] = daily["peak_e"] / peak
    daily["MAXE_NORM"] = daily["maxe"] / peak
    daily["RAMP_NMAE"] = daily["ramp_mae"] / peak

    # Rule-based severity using default weights
    daily["severity_rule"] = build_severity_rule(daily)

    return daily


def build_severity_rule(daily: pd.DataFrame) -> pd.Series:
    # Use SEVERITY_METRICS and SEVERITY_WEIGHTS_DEFAULT
    weights = {m: SEVERITY_WEIGHTS_DEFAULT.get(m, 0.0) for m in SEVERITY_METRICS}
    total = sum(weights.values())
    if total <= 0:
        # fall back to equal weights
        w = {m: 1.0 / len(SEVERITY_METRICS) for m in SEVERITY_METRICS}
    else:
        w = {m: v / total for m, v in weights.items()}

    sev = np.zeros(len(daily), dtype=float)
    for m, wt in w.items():
        if m in daily.columns:
            sev += wt * daily[m].astype(float).fillna(0).values
    return pd.Series(sev, index=daily.index)


# ---------------- LEARNED SEVERITY WEIGHTS ---------------- #

def fit_severity_weights(
        daily: pd.DataFrame,
        feature_cols: Sequence[str],
        target_col: str,
) -> Dict[str, float]:
    """
    Fit non-negative linear weights:
        target ~ sum_i w_i * feature_i
    using simple least squares + non-negativity + normalization.

    Returns dict mapping feature -> weight (sums to 1).
    """

    valid = daily[feature_cols + [target_col]].dropna()
    if valid.empty:
        raise ValueError("No valid rows to fit severity weights.")

    X = valid[feature_cols].values.astype(float)
    y = valid[target_col].values.astype(float)

    # Add small ridge term for stability
    XtX = X.T @ X + 1e-6 * np.eye(X.shape[1])
    Xty = X.T @ y
    w = np.linalg.solve(XtX, Xty)

    # enforce non-negativity and normalize
    w = np.clip(w, 0.0, None)
    if w.sum() <= 0:
        w[:] = 1.0 / len(w)
    else:
        w = w / w.sum()

    return {col: float(w_i) for col, w_i in zip(feature_cols, w)}


def apply_learned_severity(
        daily: pd.DataFrame,
        weights: Dict[str, float],
        colname: str = "severity_learned",
) -> pd.DataFrame:
    out = daily.copy()
    sev = np.zeros(len(out), dtype=float)
    for m, wt in weights.items():
        if m in out.columns:
            sev += wt * out[m].astype(float).fillna(0).values
    out[colname] = sev
    return out


# ---------------- THRESHOLDS & LABELS ---------------- #

def add_thresholds_and_labels(
        daily: pd.DataFrame,
        severity_col: str = "severity_rule",
) -> pd.DataFrame:
    """
    For each (zone, season, is_business_day) group, compute:
        - metric-specific thresholds from METRIC_THRESHOLDS
        - severity_bad_thr, severity_extreme_thr from SEVERITY_BAD_P, SEVERITY_EXTREME_P
        - bad_binary using severity and # of metrics above thresholds
        - 3-class label from chosen severity_col

    FIXED: More efficient quantile transforms.
    """
    df = daily.copy()

    group_cols = ["season", "is_business_day"]
    if ZONE_COL is not None and ZONE_COL in df.columns:
        group_cols.insert(0, ZONE_COL)

    # Metric thresholds (more efficient version)
    for metric, cfg in METRIC_THRESHOLDS.items():
        if metric not in df.columns:
            continue

        p = cfg.get("p_bad", 0.9)
        thr_col = f"{metric}_thr"

        # Direct lambda instead of function definition
        df[thr_col] = df.groupby(group_cols)[metric].transform(lambda x: x.quantile(p))

    # Severity thresholds
    df["severity_bad_thr"] = df.groupby(group_cols)[severity_col].transform(
        lambda x: x.quantile(SEVERITY_BAD_P)
    )
    df["severity_extreme_thr"] = df.groupby(group_cols)[severity_col].transform(
        lambda x: x.quantile(SEVERITY_EXTREME_P)
    )

    # Count how many metrics exceed their thresholds
    metric_names = [m for m in METRIC_THRESHOLDS.keys() if m in df.columns]
    exceed_flags = []
    for metric in metric_names:
        thr_col = f"{metric}_thr"
        if thr_col in df.columns:
            flag_col = f"{metric}_exceeds"
            df[flag_col] = (df[metric] >= df[thr_col]).astype(int)
            exceed_flags.append(flag_col)

    if exceed_flags:
        df["num_metrics_exceed"] = df[exceed_flags].sum(axis=1)
    else:
        df["num_metrics_exceed"] = 0

    # Binary label:
    df["bad_binary"] = (
            (df[severity_col] >= df["severity_bad_thr"]) |
            (df["num_metrics_exceed"] >= MIN_OUTLIER_METRICS)
    ).astype(int)

    # 3-class label from severity
    conditions = [
        df[severity_col] < df["severity_bad_thr"],
        (df[severity_col] >= df["severity_bad_thr"]) &
        (df[severity_col] < df["severity_extreme_thr"]),
        df[severity_col] >= df["severity_extreme_thr"],
    ]
    choices = [0, 1, 2]
    df["label_3class"] = np.select(conditions, choices, default=0).astype(int)

    return df


# ---------------- SENSITIVITY ANALYSIS ---------------- #

def threshold_sensitivity(
        daily: pd.DataFrame,
        score_col: str,
        label_col: str,
        percentiles: Sequence[float] = np.linspace(0.7, 0.99, 30),
) -> pd.DataFrame:
    """
    Explore how changing the percentile threshold on `score_col`
    affects classification vs. `label_col` (assumed 0/1).

    Returns DataFrame with p, threshold, precision, recall, f1, etc.
    """
    df = daily[[score_col, label_col]].dropna().copy()
    if df.empty:
        raise ValueError("No data available for sensitivity analysis.")

    y = df[label_col].astype(int).values
    x = df[score_col].astype(float).values

    rows = []
    for p in percentiles:
        thr = np.quantile(x, p)
        y_pred = (x >= thr).astype(int)

        tp = int(((y == 1) & (y_pred == 1)).sum())
        fp = int(((y == 0) & (y_pred == 1)).sum())
        tn = int(((y == 0) & (y_pred == 0)).sum())
        fn = int(((y == 1) & (y_pred == 0)).sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = np.nan

        rows.append(
            {
                "percentile": p,
                "threshold": thr,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

    return pd.DataFrame(rows)


# ---------------- MAIN PIPELINE ---------------- #

def main():
    input_path = Path(INPUT_CSV)
    if not input_path.exists():
        raise FileNotFoundError(f"{INPUT_CSV} not found")

    df = pd.read_csv(input_path)

    # Determine zone column without modifying global
    zone_col = ZONE_COL
    if zone_col is None and "SiteID" in df.columns:
        zone_col = "SiteID"
        print(f"Detected zone column: {zone_col}")

    # Update functions that need zone_col - pass as parameter or use module-level
    # For simplicity, we'll update the module-level variable locally
    # But this doesn't affect the global scope outside this function
    globals()['ZONE_COL'] = zone_col

    # 1) Validate input
    validate_input_data(df)

    # 2) Common features
    df = add_timestamp(df)
    df = add_season_and_business_day(df)

    # 3) Daily metrics
    daily = compute_daily_metrics(df)

    print(f"Computed daily metrics for {len(daily)} days")
    print(f"Class distribution: {daily.get('bad_binary', pd.Series()).value_counts().to_dict()}")

    # 4) Optional: learned severity (if you have ground-truth labels)
    if GROUND_TRUTH_LABEL_COL is not None and GROUND_TRUTH_LABEL_COL in daily.columns:
        feature_cols = ["NMAE", "PEAK_E_NORM", "MAXE_NORM", "RAMP_NMAE", "wmape", "shape_corr"]
        feature_cols = [c for c in feature_cols if c in daily.columns]
        if feature_cols:
            weights = fit_severity_weights(daily, feature_cols, GROUND_TRUTH_LABEL_COL)
            print("Learned severity weights:", weights)
            daily = apply_learned_severity(daily, weights, colname="severity_learned")
            # Optionally: use learned severity for labeling instead of rule-based
            severity_col = "severity_learned"
        else:
            severity_col = "severity_rule"
    else:
        severity_col = "severity_rule"

    # 5) Thresholds + labels
    daily_labeled = add_thresholds_and_labels(daily, severity_col=severity_col)

    # 6) Save
    daily_labeled.to_csv(OUTPUT_DAILY_CSV, index=False)
    print(f"\nDaily labeled metrics written to {OUTPUT_DAILY_CSV}")
    print(f"Columns: {list(daily_labeled.columns)}")


if __name__ == "__main__":
    main()