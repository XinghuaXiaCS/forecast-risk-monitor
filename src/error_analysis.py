"""
error_analysis.py


Standalone script for deep error analysis of predictive model.
Works with YOUR actual file structure:
- daily_risk_scores.csv: date, y_true, risk_score, split
- daily_labels.csv: date, bad_binary, severity_rule, NMAE, PEAK_E_NORM, etc.
- daily_risk_features.csv: date, [features...]

Usage:
    python model_error_analysis.py

Requirements:
    - daily_risk_scores.csv (from predictive_modeling.py)
    - daily_risk_features.csv (from risk_feature_builder.py)
    - daily_labels.csv (from performance_labeling.py)
"""

from pathlib import Path
from typing import Optional, List, Tuple
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, classification_report,
    precision_score, recall_score, f1_score,
    roc_curve, roc_auc_score, precision_recall_curve,
)

warnings.filterwarnings('ignore')

# Try to import seaborn, but use matplotlib if not available
try:
    import seaborn as sns

    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False
    print("Note: seaborn not installed, using matplotlib for all plots")

# ============================================================================
# CONFIGURATION
# ============================================================================

# Input files
RISK_SCORES_CSV = "daily_risk_scores.csv"
FEATURES_CSV = "daily_risk_features.csv"
LABELS_CSV = "daily_labels.csv"

# Output directory
OUTPUT_DIR = "error_analysis"

# Analysis options
ENABLE_PLOTS = True
TOP_N_FEATURES = 10

# IMPORTANT: Threshold for converting risk_score to binary predictions
# Use the optimal threshold from your predictive_modeling.py output (was 0.789)
THRESHOLD = 0.789

# Filter to specific split? (None for all, or 'test', 'val', 'train')
FILTER_SPLIT = None  # Set to 'test' to analyze only test set


# ============================================================================
# LOAD AND PREPARE DATA
# ============================================================================

def load_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load risk scores, features, and labels."""
    print("Loading data...")

    risk_df = pd.read_csv(RISK_SCORES_CSV)
    features_df = pd.read_csv(FEATURES_CSV)
    labels_df = pd.read_csv(LABELS_CSV)

    print(f"Risk scores: {len(risk_df)} records")
    print(f"Features: {len(features_df)} records, {len(features_df.columns)} columns")
    print(f"Labels: {len(labels_df)} records")

    # Fix column names and create predicted column
    print("\nPreparing data...")

    # Rename y_true to actual for consistency
    if 'y_true' in risk_df.columns:
        risk_df['actual'] = risk_df['y_true']
        print("  [OK] Renamed 'y_true' to 'actual'")

    # Create predicted column from risk_score using threshold
    if 'predicted' not in risk_df.columns:
        risk_df['predicted'] = (risk_df['risk_score'] >= THRESHOLD).astype(int)
        print(f"  [OK] Created 'predicted' column using threshold={THRESHOLD}")

    # Filter to specific split if requested
    if FILTER_SPLIT and 'split' in risk_df.columns:
        risk_df = risk_df[risk_df['split'] == FILTER_SPLIT].copy()
        print(f"  [OK] Filtered to {FILTER_SPLIT} split: {len(risk_df)} records")

    # Column check
    print("\nColumn availability:")
    required_risk_cols = ['date', 'actual', 'predicted', 'risk_score']
    missing_risk = [c for c in required_risk_cols if c not in risk_df.columns]
    if missing_risk:
        print(f"  [WARNING]  Risk scores missing: {missing_risk}")
    else:
        print(f"  [OK] Risk scores has all required columns")

    # Check for optional metrics (handle both lowercase and uppercase)
    optional_metrics = []
    for col in ['severity_rule', 'NMAE', 'nmae', 'PEAK_E_NORM', 'peak_e_norm', 'MAXE_NORM', 'maxe_norm']:
        if col in labels_df.columns:
            optional_metrics.append(col)

    if optional_metrics:
        print(f"  [OK] Labels has optional metrics: {optional_metrics}")
    else:
        print(f"  [INFO] Labels has minimal columns (will skip some analyses)")

    # Show basic stats
    if 'actual' in risk_df.columns and 'predicted' in risk_df.columns:
        n_actual_bad = (risk_df['actual'] == 1).sum()
        n_pred_bad = (risk_df['predicted'] == 1).sum()
        n_errors = (risk_df['actual'] != risk_df['predicted']).sum()
        print(f"\nQuick stats:")
        print(f"  Actual bad days: {n_actual_bad}")
        print(f"  Predicted bad days: {n_pred_bad}")
        print(f"  Total errors: {n_errors}")

    return risk_df, features_df, labels_df


# ============================================================================
# ANALYSIS FUNCTIONS
# ============================================================================

def analyze_false_negatives_detailed(
        risk_df: pd.DataFrame,
        features_df: pd.DataFrame,
        labels_df: pd.DataFrame,
) -> pd.DataFrame:
    """Deep dive into false negatives (missed bad days)."""
    print("\n" + "=" * 60)
    print("FALSE NEGATIVE ANALYSIS (Missed Bad Days)")
    print("=" * 60)

    # Build list of columns to merge from labels (handle uppercase and lowercase)
    available_cols = ['date']
    col_mapping = {}

    # Check for severity and error metrics
    for desired, alternatives in [
        ('severity_rule', ['severity_rule']),
        ('nmae', ['NMAE', 'nmae']),
        ('peak_e_norm', ['PEAK_E_NORM', 'peak_e_norm']),
        ('maxe_norm', ['MAXE_NORM', 'maxe_norm']),
    ]:
        for alt in alternatives:
            if alt in labels_df.columns:
                available_cols.append(alt)
                col_mapping[alt] = desired
                break

    # Merge data
    merged = risk_df.copy()
    if len(available_cols) > 1:
        merged = merged.merge(labels_df[available_cols], on='date', how='left', suffixes=('', '_label'))

    # Rename columns to standard names
    merged = merged.rename(columns=col_mapping)

    # Also merge features
    merged = merged.merge(features_df, on='date', how='left', suffixes=('', '_feat'))

    # Identify false negatives
    fn_mask = (merged['actual'] == 1) & (merged['predicted'] == 0)
    fn_df = merged[fn_mask].copy()

    if len(fn_df) == 0:
        print("No false negatives found!")
        return pd.DataFrame()

    print(f"\nTotal false negatives: {len(fn_df)}")
    print(f"False negative rate: {len(fn_df) / (merged['actual'] == 1).sum():.1%}")

    # Statistics
    print(f"\nRisk score statistics:")
    print(f"  Min:  {fn_df['risk_score'].min():.3f}")
    print(f"  Mean: {fn_df['risk_score'].mean():.3f}")
    print(f"  Max:  {fn_df['risk_score'].max():.3f}")

    # Severity statistics (if available)
    if 'severity_rule' in fn_df.columns:
        print(f"\nSeverity statistics:")
        print(f"  Min:  {fn_df['severity_rule'].min():.3f}")
        print(f"  Mean: {fn_df['severity_rule'].mean():.3f}")
        print(f"  Max:  {fn_df['severity_rule'].max():.3f}")

    # Most surprising misses (lowest risk scores)
    print(f"\nTop 10 most surprising misses (lowest predicted risk):")
    cols_to_show = ['date', 'risk_score']
    for col in ['severity_rule', 'nmae', 'peak_e_norm']:
        if col in fn_df.columns:
            cols_to_show.append(col)
    print(fn_df[cols_to_show].nsmallest(10, 'risk_score').to_string(index=False))

    # Severity breakdown (if available)
    if 'severity_rule' in fn_df.columns:
        severity_bins = [0, 0.5, 0.8, 1.0]
        severity_labels = ['mild', 'moderate', 'severe']
        fn_df['severity_category'] = pd.cut(fn_df['severity_rule'],
                                            bins=severity_bins,
                                            labels=severity_labels)

        print(f"\nFalse negatives by severity:")
        print(fn_df['severity_category'].value_counts().sort_index())

    # Temporal patterns
    if 'date' in fn_df.columns:
        fn_df['date_dt'] = pd.to_datetime(fn_df['date'], format='%Y%m%d')
        fn_df['month'] = fn_df['date_dt'].dt.month
        fn_df['dow'] = fn_df['date_dt'].dt.dayofweek

        print(f"\nFalse negatives by month:")
        monthly = fn_df['month'].value_counts().sort_index()
        for month, count in monthly.items():
            print(f"  {month:2d}: {count:3d} days")

        print(f"\nFalse negatives by day of week:")
        dow_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        dow_counts = fn_df['dow'].value_counts().sort_index()
        for dow, count in dow_counts.items():
            print(f"  {dow_names[dow]}: {count:2d} days")

    return fn_df


def analyze_false_positives_detailed(
        risk_df: pd.DataFrame,
        features_df: pd.DataFrame,
        labels_df: pd.DataFrame,
) -> pd.DataFrame:
    """Deep dive into false positives (false alarms)."""
    print("\n" + "=" * 60)
    print("FALSE POSITIVE ANALYSIS (False Alarms)")
    print("=" * 60)

    # Build list of columns to merge from labels
    available_cols = ['date']
    col_mapping = {}

    # Check for severity and error metrics
    for desired, alternatives in [
        ('severity_rule', ['severity_rule']),
        ('nmae', ['NMAE', 'nmae']),
        ('peak_e_norm', ['PEAK_E_NORM', 'peak_e_norm']),
        ('maxe_norm', ['MAXE_NORM', 'maxe_norm']),
    ]:
        for alt in alternatives:
            if alt in labels_df.columns:
                available_cols.append(alt)
                col_mapping[alt] = desired
                break

    # Merge data
    merged = risk_df.copy()
    if len(available_cols) > 1:
        merged = merged.merge(labels_df[available_cols], on='date', how='left', suffixes=('', '_label'))

    # Rename columns
    merged = merged.rename(columns=col_mapping)

    # Also merge features
    merged = merged.merge(features_df, on='date', how='left', suffixes=('', '_feat'))

    # Identify false positives
    fp_mask = (merged['actual'] == 0) & (merged['predicted'] == 1)
    fp_df = merged[fp_mask].copy()

    if len(fp_df) == 0:
        print("No false positives found!")
        return pd.DataFrame()

    print(f"\nTotal false positives: {len(fp_df)}")
    print(f"False positive rate: {len(fp_df) / (merged['actual'] == 0).sum():.1%}")

    # Statistics
    print(f"\nRisk score statistics:")
    print(f"  Min:  {fp_df['risk_score'].min():.3f}")
    print(f"  Mean: {fp_df['risk_score'].mean():.3f}")
    print(f"  Max:  {fp_df['risk_score'].max():.3f}")

    # Severity statistics (if available)
    if 'severity_rule' in fp_df.columns:
        print(f"\nSeverity statistics (they were actually good days):")
        print(f"  Min:  {fp_df['severity_rule'].min():.3f}")
        print(f"  Mean: {fp_df['severity_rule'].mean():.3f}")
        print(f"  Max:  {fp_df['severity_rule'].max():.3f}")

    # Highest confidence false alarms
    print(f"\nTop 10 highest confidence false alarms:")
    cols_to_show = ['date', 'risk_score']
    for col in ['severity_rule', 'nmae', 'peak_e_norm']:
        if col in fp_df.columns:
            cols_to_show.append(col)
    print(fp_df[cols_to_show].nlargest(10, 'risk_score').to_string(index=False))

    # How close were they to being bad?
    if 'severity_rule' in fp_df.columns and 'severity_rule' in labels_df.columns:
        print(f"\nHow close to bad threshold?")
        all_severity = labels_df['severity_rule'].quantile(0.80)
        fp_df['distance_to_bad'] = all_severity - fp_df['severity_rule']
        print(f"  Mean distance from bad threshold: {fp_df['distance_to_bad'].mean():.3f}")
        near_miss = (fp_df['distance_to_bad'] < 0.1).sum()
        print(f"  Near-misses (within 0.1): {near_miss} / {len(fp_df)}")

    return fp_df


def compare_error_groups(
        fn_df: pd.DataFrame,
        fp_df: pd.DataFrame,
        features_df: pd.DataFrame,
        top_n: int = 10,
) -> None:
    """Compare feature distributions between false negatives and false positives."""
    print("\n" + "=" * 60)
    print("COMPARING ERROR GROUPS")
    print("=" * 60)

    if fn_df.empty and fp_df.empty:
        print("No errors to compare!")
        return

    # Get numeric feature columns
    feature_cols = [c for c in features_df.columns
                    if c not in ['date', 'date_dt'] and
                    pd.api.types.is_numeric_dtype(features_df[c])]

    # Calculate mean differences
    differences = []
    for col in feature_cols:
        if col in fn_df.columns and col in fp_df.columns:
            fn_mean = fn_df[col].mean()
            fp_mean = fp_df[col].mean()
            overall_mean = features_df[col].mean()

            differences.append({
                'feature': col,
                'fn_mean': fn_mean,
                'fp_mean': fp_mean,
                'overall_mean': overall_mean,
                'fn_vs_overall': fn_mean - overall_mean,
                'fp_vs_overall': fp_mean - overall_mean,
                'fn_vs_fp': fn_mean - fp_mean,
            })

    df_diff = pd.DataFrame(differences)

    if df_diff.empty:
        print("Not enough data for comparison")
        return

    # Top features differentiating FN from overall
    print(f"\nTop {top_n} features where FN differs most from average:")
    df_diff['fn_abs_diff'] = df_diff['fn_vs_overall'].abs()
    top_fn = df_diff.nlargest(top_n, 'fn_abs_diff')
    print(top_fn[['feature', 'fn_vs_overall']].to_string(index=False))

    # Top features differentiating FP from overall
    if not fp_df.empty:
        print(f"\nTop {top_n} features where FP differs most from average:")
        df_diff['fp_abs_diff'] = df_diff['fp_vs_overall'].abs()
        top_fp = df_diff.nlargest(top_n, 'fp_abs_diff')
        print(top_fp[['feature', 'fp_vs_overall']].to_string(index=False))


def analyze_why_errors_happen(
        risk_df: pd.DataFrame,
        features_df: pd.DataFrame,
        labels_df: pd.DataFrame,
) -> None:
    """
    CAUSAL ANALYSIS: Why are errors happening?

    This goes beyond statistics to identify ROOT CAUSES and provide ACTIONABLE insights.
    """
    print("\n" + "=" * 60)
    print("CAUSAL ANALYSIS: WHY ERRORS HAPPEN")
    print("=" * 60)

    # Merge all data
    available_cols = ['date']
    col_mapping = {}
    for desired, alternatives in [
        ('severity_rule', ['severity_rule']),
        ('nmae', ['NMAE', 'nmae']),
        ('peak_e_norm', ['PEAK_E_NORM', 'peak_e_norm']),
        ('maxe_norm', ['MAXE_NORM', 'maxe_norm']),
        ('bad_binary', ['bad_binary']),
    ]:
        for alt in alternatives:
            if alt in labels_df.columns:
                available_cols.append(alt)
                col_mapping[alt] = desired
                break

    merged = risk_df.copy()
    if len(available_cols) > 1:
        merged = merged.merge(labels_df[available_cols], on='date', how='left', suffixes=('', '_label'))
    merged = merged.rename(columns=col_mapping)
    merged = merged.merge(features_df, on='date', how='left', suffixes=('', '_feat'))

    # Define groups for comparison
    fn_mask = (merged['actual'] == 1) & (merged['predicted'] == 0)  # False Negatives
    tp_mask = (merged['actual'] == 1) & (merged['predicted'] == 1)  # True Positives
    fp_mask = (merged['actual'] == 0) & (merged['predicted'] == 1)  # False Positives
    tn_mask = (merged['actual'] == 0) & (merged['predicted'] == 0)  # True Negatives

    fn_df = merged[fn_mask]
    tp_df = merged[tp_mask]
    fp_df = merged[fp_mask]
    tn_df = merged[tn_mask]

    print(f"\nPrediction breakdown:")
    print(f"  False Negatives (missed bad days): {len(fn_df)}")
    print(f"  True Positives (caught bad days):  {len(tp_df)}")
    print(f"  False Positives (false alarms):    {len(fp_df)}")
    print(f"  True Negatives (correct good):     {len(tn_df)}")

    if fn_df.empty:
        print("\n[OK] No false negatives - model catching all bad days!")
        return

    # ========================================================================
    # KEY QUESTION 1: Are FN mild or severe bad days?
    # ========================================================================
    print("\n" + "-" * 60)
    print("1. SEVERITY ANALYSIS: Are missed days mild or severe?")
    print("-" * 60)

    if 'severity_rule' in merged.columns:
        fn_severity_mean = fn_df['severity_rule'].mean()
        tp_severity_mean = tp_df['severity_rule'].mean()

        print(f"\nAverage severity:")
        print(f"  False Negatives (missed): {fn_severity_mean:.3f}")
        print(f"  True Positives (caught):  {tp_severity_mean:.3f}")
        print(f"  Difference: {tp_severity_mean - fn_severity_mean:.3f}")

        if fn_severity_mean < tp_severity_mean:
            print(f"\n* INSIGHT: Model misses MILD bad days (severity {fn_severity_mean:.3f})")
            print(f"   Model catches SEVERE bad days (severity {tp_severity_mean:.3f})")
            print(f"\n   [WARNING]  PROBLEM: Threshold too high - misses borderline cases")
            print(f"   [OK] ACTION: Lower threshold OR add features for mild bad days")
        else:
            print(f"\n* INSIGHT: Model missing both mild AND severe bad days")
            print(f"   [WARNING]  PROBLEM: Systematic feature gap")

    # ========================================================================
    # KEY QUESTION 2: What features distinguish FN from TP?
    # ========================================================================
    print("\n" + "-" * 60)
    print("2. FEATURE ANALYSIS: FN vs TP (why model misses these?)")
    print("-" * 60)

    # Get numeric features
    feature_cols = [c for c in features_df.columns
                    if c not in ['date', 'date_dt'] and
                    pd.api.types.is_numeric_dtype(features_df[c])]

    # Compare FN vs TP
    comparisons = []
    for col in feature_cols:
        if col in fn_df.columns and col in tp_df.columns:
            fn_mean = fn_df[col].mean()
            tp_mean = tp_df[col].mean()
            diff = fn_mean - tp_mean

            # Calculate effect size (Cohen's d)
            pooled_std = np.sqrt((fn_df[col].std() ** 2 + tp_df[col].std() ** 2) / 2)
            if pooled_std > 0:
                effect_size = diff / pooled_std
            else:
                effect_size = 0

            comparisons.append({
                'feature': col,
                'fn_mean': fn_mean,
                'tp_mean': tp_mean,
                'difference': diff,
                'effect_size': effect_size,
            })

    df_comp = pd.DataFrame(comparisons)

    if not df_comp.empty:
        df_comp['abs_effect'] = df_comp['effect_size'].abs()
        top_features = df_comp.nlargest(10, 'abs_effect')

        print(f"\nTop 10 features that distinguish FN from TP:")
        print(f"(Effect size: >0.5 = medium, >0.8 = large difference)")
        print()
        for _, row in top_features.iterrows():
            direction = "HIGHER" if row['difference'] > 0 else "LOWER"
            significance = ""
            if abs(row['effect_size']) > 0.8:
                significance = " [WARNING] LARGE"
            elif abs(row['effect_size']) > 0.5:
                significance = " * MEDIUM"

            print(f"  {row['feature']:30s}: {direction} in FN by {abs(row['difference']):8.3f}  "
                  f"(effect={row['effect_size']:+.2f}){significance}")

        # Key insights
        print("\n* KEY INSIGHTS:")
        large_effects = top_features[top_features['abs_effect'] > 0.8]
        if not large_effects.empty:
            print(f"   {len(large_effects)} features show LARGE differences between FN and TP")
            print(f"   These are the features where FN look very different from TP:")
            for feat in large_effects['feature'].head(5):
                print(f"     - {feat}")
            print(f"\n   [OK] ACTION: Add interaction terms or non-linear features for these")
        else:
            print(f"   No large effect sizes - FN look similar to TP in features")
            print(f"   [WARNING]  PROBLEM: Model lacks discriminative features for mild bad days")
            print(f"   [OK] ACTION: Engineer new features specifically for borderline cases")

    # ========================================================================
    # KEY QUESTION 3: Are errors systematic (patterns in time/conditions)?
    # ========================================================================
    print("\n" + "-" * 60)
    print("3. SYSTEMATIC PATTERNS: When/where do errors cluster?")
    print("-" * 60)

    if 'date' in fn_df.columns:
        fn_df_temp = fn_df.copy()
        tp_df_temp = tp_df.copy()

        fn_df_temp['date_dt'] = pd.to_datetime(fn_df_temp['date'], format='%Y%m%d')
        tp_df_temp['date_dt'] = pd.to_datetime(tp_df_temp['date'], format='%Y%m%d')

        fn_df_temp['month'] = fn_df_temp['date_dt'].dt.month
        tp_df_temp['month'] = tp_df_temp['date_dt'].dt.month

        # Compare monthly distribution
        fn_monthly = fn_df_temp['month'].value_counts(normalize=True).sort_index()
        tp_monthly = tp_df_temp['month'].value_counts(normalize=True).sort_index()

        print(f"\nMonthly distribution comparison:")
        print(f"{'Month':<10} {'FN %':>8} {'TP %':>8} {'Diff':>8}")
        print("-" * 35)
        for month in range(1, 13):
            fn_pct = fn_monthly.get(month, 0) * 100
            tp_pct = tp_monthly.get(month, 0) * 100
            diff = fn_pct - tp_pct
            marker = " [WARNING]" if abs(diff) > 3 else ""
            print(f"{month:2d}         {fn_pct:7.1f}% {tp_pct:7.1f}% {diff:+7.1f}%{marker}")

        # Statistical test for seasonal clustering
        months_over_represented = [m for m in range(1, 13)
                                   if (fn_monthly.get(m, 0) - tp_monthly.get(m, 0)) > 0.03]

        if months_over_represented:
            print(f"\n* INSIGHT: FN over-represented in months: {months_over_represented}")
            seasons = {
                'Summer': [6, 7, 8],
                'Fall': [9, 10, 11],
                'Winter': [12, 1, 2],
                'Spring': [3, 4, 5],
            }
            for season, months in seasons.items():
                if any(m in months_over_represented for m in months):
                    print(f"   [WARNING]  {season} months have more misses")
            print(f"\n   [OK] ACTION: Add season-specific features or separate models per season")
        else:
            print(f"\n[OK] Errors spread evenly across months - no seasonal pattern")

    # ========================================================================
    # KEY QUESTION 4: Risk score distribution - threshold issue?
    # ========================================================================
    print("\n" + "-" * 60)
    print("4. THRESHOLD ANALYSIS: Is threshold the problem?")
    print("-" * 60)

    print(f"\nRisk score distribution:")
    print(f"  False Negatives: {fn_df['risk_score'].mean():.3f} +/- {fn_df['risk_score'].std():.3f}")
    print(f"  True Positives:  {tp_df['risk_score'].mean():.3f} +/- {tp_df['risk_score'].std():.3f}")

    # Check how many FN are close to threshold
    current_threshold = THRESHOLD
    near_threshold = ((fn_df['risk_score'] >= current_threshold - 0.1) &
                      (fn_df['risk_score'] < current_threshold))
    n_near = near_threshold.sum()

    print(f"\nFN near threshold ({current_threshold - 0.1:.2f} to {current_threshold:.2f}): {n_near} / {len(fn_df)}")

    if n_near > len(fn_df) * 0.3:
        print(f"\n* INSIGHT: {n_near / len(fn_df):.0%} of FN are near threshold")
        print(f"   [WARNING]  PROBLEM: Threshold may be too high")
        print(f"   [OK] ACTION: Lower threshold to {current_threshold - 0.05:.3f} or {current_threshold - 0.1:.3f}")
        print(f"   TRADE-OFF: Will increase false alarms")
    else:
        print(f"\n* INSIGHT: Most FN have risk scores far below threshold")
        print(f"   [WARNING]  PROBLEM: Model fundamentally doesn't recognize these as risky")
        print(f"   [OK] ACTION: Need better features, not just threshold adjustment")

    # ========================================================================
    # ACTIONABLE RECOMMENDATIONS
    # ========================================================================
    print("\n" + "=" * 60)
    print("ACTIONABLE RECOMMENDATIONS")
    print("=" * 60)

    recommendations = []

    # Severity-based recommendations
    if 'severity_rule' in merged.columns:
        fn_severity_mean = fn_df['severity_rule'].mean()
        tp_severity_mean = tp_df['severity_rule'].mean()
        if fn_severity_mean < tp_severity_mean * 0.8:
            recommendations.append({
                'priority': 'HIGH',
                'issue': 'Model missing mild bad days',
                'action': f'Lower threshold from {THRESHOLD:.3f} to {THRESHOLD - 0.10:.3f}',
                'expected_impact': 'Catch more mild bad days, but increase false alarms'
            })

    # Feature-based recommendations
    if not df_comp.empty:
        large_effects = df_comp[df_comp['abs_effect'] > 0.8]
        if not large_effects.empty:
            top_feature = large_effects.iloc[0]['feature']
            recommendations.append({
                'priority': 'HIGH',
                'issue': f'FN have very different {top_feature}',
                'action': f'Add interaction term: {top_feature} x severity',
                'expected_impact': 'Improve detection of specific failure modes'
            })

    # Threshold recommendations
    if n_near > len(fn_df) * 0.3:
        recommendations.append({
            'priority': 'MEDIUM',
            'issue': f'{n_near} FN are near threshold',
            'action': 'Use multi-level alert system (high/medium/low risk)',
            'expected_impact': 'Provide nuanced warnings instead of binary'
        })

    # General recommendation
    if len(recommendations) == 0:
        recommendations.append({
            'priority': 'MEDIUM',
            'issue': 'FN are fundamentally different from TP',
            'action': 'Engineer features specific to mild forecast errors',
            'expected_impact': 'Improve detection of borderline cases'
        })

    print()
    for i, rec in enumerate(recommendations, 1):
        print(f"{i}. [{rec['priority']:6s}] {rec['issue']}")
        print(f"   -> Action: {rec['action']}")
        print(f"   -> Impact: {rec['expected_impact']}")
        print()


def analyze_performance_by_threshold(
        risk_df: pd.DataFrame,
) -> pd.DataFrame:
    """Analyze how performance metrics change with different thresholds."""
    print("\n" + "=" * 60)
    print("THRESHOLD SENSITIVITY ANALYSIS")
    print("=" * 60)

    thresholds = np.linspace(0.1, 0.9, 17)

    results = []
    for threshold in thresholds:
        y_pred_at_threshold = (risk_df['risk_score'] >= threshold).astype(int)

        precision = precision_score(risk_df['actual'], y_pred_at_threshold, zero_division=0)
        recall = recall_score(risk_df['actual'], y_pred_at_threshold, zero_division=0)
        f1 = f1_score(risk_df['actual'], y_pred_at_threshold, zero_division=0)

        results.append({
            'threshold': threshold,
            'precision': precision,
            'recall': recall,
            'f1': f1,
        })

    df_results = pd.DataFrame(results)

    print("\nPerformance at key thresholds:")
    key_thresholds = [0.5, 0.7, THRESHOLD, 0.85, 0.9]
    for t in key_thresholds:
        row = df_results.iloc[(df_results['threshold'] - t).abs().argsort()[0]]
        marker = " <- CURRENT" if abs(row['threshold'] - THRESHOLD) < 0.01 else ""
        print(
            f"  {row['threshold']:.2f}: Precision={row['precision']:.3f}, Recall={row['recall']:.3f}, F1={row['f1']:.3f}{marker}")

    # Best F1
    best_f1_idx = df_results['f1'].idxmax()
    print(
        f"\nBest F1 score: {df_results.loc[best_f1_idx, 'f1']:.3f} at threshold={df_results.loc[best_f1_idx, 'threshold']:.3f}")

    return df_results


def create_visualizations(
        risk_df: pd.DataFrame,
        fn_df: pd.DataFrame,
        fp_df: pd.DataFrame,
        threshold_df: pd.DataFrame,
        output_dir: Path,
) -> None:
    """Create visualization plots for error analysis."""
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)

    output_dir.mkdir(exist_ok=True)

    # 1. Risk score distribution by error type
    fig, ax = plt.subplots(figsize=(10, 6))

    tn = risk_df[(risk_df['actual'] == 0) & (risk_df['predicted'] == 0)]
    tp = risk_df[(risk_df['actual'] == 1) & (risk_df['predicted'] == 1)]

    ax.hist(tn['risk_score'], bins=30, alpha=0.5, label='True Negative', color='green')
    ax.hist(tp['risk_score'], bins=30, alpha=0.5, label='True Positive', color='blue')
    if not fn_df.empty:
        ax.hist(fn_df['risk_score'], bins=30, alpha=0.5, label='False Negative', color='red')
    if not fp_df.empty:
        ax.hist(fp_df['risk_score'], bins=30, alpha=0.5, label='False Positive', color='orange')

    ax.axvline(THRESHOLD, color='black', linestyle='--', linewidth=2, label=f'Threshold={THRESHOLD}')
    ax.set_xlabel('Risk Score')
    ax.set_ylabel('Count')
    ax.set_title('Risk Score Distribution by Prediction Type')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plot_path = output_dir / 'risk_score_distribution.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {plot_path}")
    plt.close()

    # 2. Threshold sensitivity curves
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(threshold_df['threshold'], threshold_df['precision'],
            marker='o', label='Precision', linewidth=2)
    ax.plot(threshold_df['threshold'], threshold_df['recall'],
            marker='s', label='Recall', linewidth=2)
    ax.plot(threshold_df['threshold'], threshold_df['f1'],
            marker='^', label='F1 Score', linewidth=2)

    ax.axvline(THRESHOLD, color='red', linestyle='--', linewidth=2, alpha=0.7, label=f'Current={THRESHOLD}')
    ax.set_xlabel('Threshold')
    ax.set_ylabel('Score')
    ax.set_title('Performance Metrics vs. Threshold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    plot_path = output_dir / 'threshold_sensitivity.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {plot_path}")
    plt.close()

    # 3. Confusion matrix heatmap
    cm = confusion_matrix(risk_df['actual'], risk_df['predicted'])

    fig, ax = plt.subplots(figsize=(8, 6))

    if HAS_SEABORN:
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Good', 'Bad'], yticklabels=['Good', 'Bad'])
    else:
        im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
        ax.figure.colorbar(im, ax=ax)

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], 'd'),
                        ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black",
                        fontsize=14, fontweight='bold')

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Good', 'Bad'])
        ax.set_yticklabels(['Good', 'Bad'])

    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title('Confusion Matrix')

    plot_path = output_dir / 'confusion_matrix.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {plot_path}")
    plt.close()

    print("\nVisualizations complete!")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Run complete error analysis."""
    print("=" * 60)
    print("MODEL ERROR ANALYSIS")
    print("=" * 60)

    # Create output directory
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(exist_ok=True)

    # Load data
    risk_df, features_df, labels_df = load_data()

    # False negative analysis
    fn_df = analyze_false_negatives_detailed(risk_df, features_df, labels_df)
    if not fn_df.empty:
        fn_path = output_dir / "false_negatives_detailed.csv"
        fn_df.to_csv(fn_path, index=False)
        print(f"\nSaved detailed false negatives to: {fn_path}")

    # False positive analysis
    fp_df = analyze_false_positives_detailed(risk_df, features_df, labels_df)
    if not fp_df.empty:
        fp_path = output_dir / "false_positives_detailed.csv"
        fp_df.to_csv(fp_path, index=False)
        print(f"Saved detailed false positives to: {fp_path}")

    # Compare error groups
    compare_error_groups(fn_df, fp_df, features_df)

    # CAUSAL ANALYSIS: Why errors happen (new!)
    analyze_why_errors_happen(risk_df, features_df, labels_df)

    # Threshold sensitivity
    threshold_df = analyze_performance_by_threshold(risk_df)
    threshold_path = output_dir / "threshold_analysis.csv"
    threshold_df.to_csv(threshold_path, index=False)
    print(f"\nSaved threshold analysis to: {threshold_path}")

    # Visualizations
    if ENABLE_PLOTS:
        create_visualizations(risk_df, fn_df, fp_df, threshold_df, output_dir)

    print("\n" + "=" * 60)
    print("ERROR ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"\nAll outputs saved to: {output_dir}/")
    print("\nGenerated files:")
    print("  - false_negatives_detailed.csv")
    print("  - false_positives_detailed.csv")
    print("  - threshold_analysis.csv")
    if ENABLE_PLOTS:
        print("  - risk_score_distribution.png")
        print("  - threshold_sensitivity.png")
        print("  - confusion_matrix.png")


if __name__ == "__main__":
    main()