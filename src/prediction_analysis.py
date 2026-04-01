"""
Comprehensive Analysis of Forecast Risk Model Predictions

Analyzes:
1. False negatives (missed bad days)
2. False positives (false alarms)
3. Weather patterns in misclassifications
4. Feature importance breakdown
5. Threshold sensitivity
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Configuration
RISK_SCORES_PATH = "daily_risk_scores.csv"
FEATURES_PATH = "daily_risk_features.csv"
LABELS_PATH = "daily_labels.csv"
FEATURE_IMPORTANCE_PATH = "feature_importance.csv"
OUTPUT_DIR = "analysis_results"

# Create output directory
Path(OUTPUT_DIR).mkdir(exist_ok=True)

print("=" * 80)
print("FORECAST RISK MODEL - PREDICTION ANALYSIS")
print("=" * 80)

# ======================== LOAD DATA ========================

print("\n1. Loading data...")
scores = pd.read_csv(RISK_SCORES_PATH)
features = pd.read_csv(FEATURES_PATH)
labels = pd.read_csv(LABELS_PATH)
fi = pd.read_csv(FEATURE_IMPORTANCE_PATH)

# Focus on test set
test_scores = scores[scores['split'] == 'test'].copy()
print(f"   Test set: {len(test_scores)} samples")

# Add predictions based on threshold
THRESHOLD = 0.241
test_scores['y_pred'] = (test_scores['risk_score'] >= THRESHOLD).astype(int)

# Merge with features for analysis
test_scores = test_scores.merge(features, on='date', how='left')

# ======================== CONFUSION MATRIX ANALYSIS ========================

print("\n2. Confusion Matrix Breakdown")
tn = len(test_scores[(test_scores['y_true'] == 0) & (test_scores['y_pred'] == 0)])
fp = len(test_scores[(test_scores['y_true'] == 0) & (test_scores['y_pred'] == 1)])
fn = len(test_scores[(test_scores['y_true'] == 1) & (test_scores['y_pred'] == 0)])
tp = len(test_scores[(test_scores['y_true'] == 1) & (test_scores['y_pred'] == 1)])

print(f"\n   True Negatives (Correct):  {tn:3d} (Good days correctly predicted)")
print(f"   False Positives (Type I):   {fp:3d} (False alarms - predicted bad but was good)")
print(f"   False Negatives (Type II):  {fn:3d} (Misses - predicted good but was bad)")
print(f"   True Positives (Correct):   {tp:3d} (Bad days correctly caught)")
print(f"\n   False Alarm Rate: {fp / (tn + fp) * 100:.1f}%")
print(f"   Miss Rate:        {fn / (fn + tp) * 100:.1f}%")

# ======================== FALSE NEGATIVES ANALYSIS ========================

print("\n" + "=" * 80)
print("3. FALSE NEGATIVES ANALYSIS (Missed Bad Days)")
print("=" * 80)

fn_cases = test_scores[(test_scores['y_true'] == 1) & (test_scores['y_pred'] == 0)].copy()
tp_cases = test_scores[(test_scores['y_true'] == 1) & (test_scores['y_pred'] == 1)].copy()

print(f"\nMissed {len(fn_cases)} out of {len(fn_cases) + len(tp_cases)} bad days")
print("\nTop 10 Closest Misses (highest risk scores among misses):")
print(fn_cases[['date', 'risk_score']].sort_values('risk_score', ascending=False).head(10).to_string(index=False))

print("\nBottom 5 Worst Misses (lowest risk scores):")
print(fn_cases[['date', 'risk_score']].sort_values('risk_score').head(5).to_string(index=False))

# Save detailed FN analysis
fn_detailed = fn_cases[['date', 'risk_score']].copy()
fn_detailed['margin_to_threshold'] = THRESHOLD - fn_detailed['risk_score']
fn_detailed = fn_detailed.sort_values('risk_score', ascending=False)
fn_detailed.to_csv(f"{OUTPUT_DIR}/false_negatives_detailed.csv", index=False)
print(f"\n   Saved: {OUTPUT_DIR}/false_negatives_detailed.csv")

# ======================== FALSE POSITIVES ANALYSIS ========================

print("\n" + "=" * 80)
print("4. FALSE POSITIVES ANALYSIS (False Alarms)")
print("=" * 80)

fp_cases = test_scores[(test_scores['y_true'] == 0) & (test_scores['y_pred'] == 1)].copy()
tn_cases = test_scores[(test_scores['y_true'] == 0) & (test_scores['y_pred'] == 0)].copy()

print(f"\nFalse alarms: {len(fp_cases)} out of {len(fp_cases) + len(tn_cases)} good days")
print("\nTop 10 Worst False Alarms (highest risk scores):")
print(fp_cases[['date', 'risk_score']].sort_values('risk_score', ascending=False).head(10).to_string(index=False))

# Save detailed FP analysis
fp_detailed = fp_cases[['date', 'risk_score']].copy()
fp_detailed['margin_above_threshold'] = fp_detailed['risk_score'] - THRESHOLD
fp_detailed = fp_detailed.sort_values('risk_score', ascending=False)
fp_detailed.to_csv(f"{OUTPUT_DIR}/false_positives_detailed.csv", index=False)
print(f"\n   Saved: {OUTPUT_DIR}/false_positives_detailed.csv")

# ======================== WEATHER PATTERN ANALYSIS ========================

print("\n" + "=" * 80)
print("5. WEATHER PATTERNS IN MISCLASSIFICATIONS")
print("=" * 80)

# Key weather features to analyze
weather_features = [
    'temp_mean', 'temp_range', 'temp_volatility_7d', 'heat_index',
    'humid_mean', 'dew_point',
    'wind_mean', 'wind_max', 'wind_volatility',
    'rain_total', 'rain_max_hourly', 'consecutive_rainy_days',
    'cloud_mean', 'cloud_max', 'cloud_optical_depth',
    'solar_total', 'solar_efficiency', 'clear_sky_solar',
    'weather_surprise_index', 'weather_anomaly_score', 'extreme_weather_count'
]

# Filter to available features
weather_features = [f for f in weather_features if f in test_scores.columns]

print("\nWeather Characteristics Comparison:")
print("-" * 80)

comparison_data = []

for feature in weather_features:
    fn_mean = fn_cases[feature].mean()
    tp_mean = tp_cases[feature].mean()
    fp_mean = fp_cases[feature].mean()
    tn_mean = tn_cases[feature].mean()

    # Compare FN vs TP (why were these bad days missed?)
    fn_vs_tp_diff = fn_mean - tp_mean
    fn_vs_tp_pct = (fn_vs_tp_diff / (tp_mean + 1e-6)) * 100

    comparison_data.append({
        'feature': feature,
        'FN_mean': fn_mean,
        'TP_mean': tp_mean,
        'FP_mean': fp_mean,
        'TN_mean': tn_mean,
        'FN_vs_TP_diff': fn_vs_tp_diff,
        'FN_vs_TP_pct': fn_vs_tp_pct
    })

comparison_df = pd.DataFrame(comparison_data)
comparison_df = comparison_df.sort_values('FN_vs_TP_pct', key=abs, ascending=False)

print("\nTop 10 Features Where Missed Bad Days Differ Most from Caught Bad Days:")
print(comparison_df.head(10)[['feature', 'FN_mean', 'TP_mean', 'FN_vs_TP_pct']].to_string(index=False))

comparison_df.to_csv(f"{OUTPUT_DIR}/weather_pattern_comparison.csv", index=False)
print(f"\n   Saved: {OUTPUT_DIR}/weather_pattern_comparison.csv")

# ======================== FEATURE IMPORTANCE BREAKDOWN ========================

print("\n" + "=" * 80)
print("6. FEATURE IMPORTANCE BREAKDOWN")
print("=" * 80)


# Categorize features
def categorize_feature(feat):
    feat_lower = feat.lower()
    if any(kw in feat_lower for kw in ['temp', 'heat', 'cdd', 'hdd', 'wind_chill']):
        return 'Temperature'
    elif any(kw in feat_lower for kw in ['humid', 'dew']):
        return 'Humidity'
    elif any(kw in feat_lower for kw in ['wind']):
        return 'Wind'
    elif any(kw in feat_lower for kw in ['rain', 'stormy']):
        return 'Rain'
    elif any(kw in feat_lower for kw in ['cloud']):
        return 'Cloud'
    elif any(kw in feat_lower for kw in ['solar', 'clear_sky']):
        return 'Solar'
    elif any(kw in feat_lower for kw in ['weather']):
        return 'Weather Composite'
    elif any(kw in feat_lower for kw in ['load', 'ramp', 'peak']):
        return 'Load'
    elif any(kw in feat_lower for kw in ['mae', 'mbe', 'maxe', 'nmae', 'dtw']):
        return 'Error History'
    elif any(kw in feat_lower for kw in ['dow', 'weekend', 'holiday', 'season', 'month', 'doy']):
        return 'Calendar'
    else:
        return 'Other'


fi['category'] = fi['feature'].apply(categorize_feature)

# Category summary
category_summary = fi.groupby('category')['importance'].agg(['sum', 'count']).sort_values('sum', ascending=False)
category_summary['pct'] = category_summary['sum'] * 100
category_summary = category_summary.round(4)

print("\nFeature Importance by Category:")
print(category_summary.to_string())

category_summary.to_csv(f"{OUTPUT_DIR}/importance_by_category.csv")
print(f"\n   Saved: {OUTPUT_DIR}/importance_by_category.csv")

# Top features per category
print("\n" + "-" * 80)
print("Top 3 Features per Category:")
print("-" * 80)
for category in category_summary.index:
    cat_features = fi[fi['category'] == category].sort_values('importance', ascending=False).head(3)
    print(f"\n{category}:")
    for _, row in cat_features.iterrows():
        print(f"  {row['feature']:40s} {row['importance']:.4f} ({row['importance'] * 100:.2f}%)")

# Save detailed feature importance
fi_detailed = fi.sort_values('importance', ascending=False)
fi_detailed.to_csv(f"{OUTPUT_DIR}/feature_importance_detailed.csv", index=False)
print(f"\n   Saved: {OUTPUT_DIR}/feature_importance_detailed.csv")

# ======================== THRESHOLD SENSITIVITY ANALYSIS ========================

print("\n" + "=" * 80)
print("7. THRESHOLD SENSITIVITY ANALYSIS")
print("=" * 80)

thresholds = np.arange(0.10, 0.50, 0.01)
results = []

for thresh in thresholds:
    test_scores['y_pred_temp'] = (test_scores['risk_score'] >= thresh).astype(int)

    tp = len(test_scores[(test_scores['y_true'] == 1) & (test_scores['y_pred_temp'] == 1)])
    fp = len(test_scores[(test_scores['y_true'] == 0) & (test_scores['y_pred_temp'] == 1)])
    fn = len(test_scores[(test_scores['y_true'] == 1) & (test_scores['y_pred_temp'] == 0)])
    tn = len(test_scores[(test_scores['y_true'] == 0) & (test_scores['y_pred_temp'] == 0)])

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    results.append({
        'threshold': thresh,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'tn': tn
    })

threshold_df = pd.DataFrame(results)

# Find optimal for different objectives
best_f1_idx = threshold_df['f1'].idxmax()
best_recall_70 = threshold_df[threshold_df['recall'] >= 0.70].iloc[0] if len(
    threshold_df[threshold_df['recall'] >= 0.70]) > 0 else threshold_df.iloc[0]
best_precision_70 = threshold_df[threshold_df['precision'] >= 0.70].iloc[-1] if len(
    threshold_df[threshold_df['precision'] >= 0.70]) > 0 else threshold_df.iloc[-1]

print("\nOptimal Thresholds for Different Objectives:")
print(f"\nCurrent threshold (F1-optimal from validation): {THRESHOLD:.3f}")
print(f"  Precision: {threshold_df.iloc[(threshold_df['threshold'] - THRESHOLD).abs().idxmin()]['precision']:.3f}")
print(f"  Recall:    {threshold_df.iloc[(threshold_df['threshold'] - THRESHOLD).abs().idxmin()]['recall']:.3f}")
print(f"  F1:        {threshold_df.iloc[(threshold_df['threshold'] - THRESHOLD).abs().idxmin()]['f1']:.3f}")

print(f"\nBest F1 on test set: {best_recall_70['threshold']:.3f}")
print(f"  Precision: {best_recall_70['precision']:.3f}")
print(f"  Recall:    {best_recall_70['recall']:.3f}")
print(f"  F1:        {best_recall_70['f1']:.3f}")

print(f"\nFor higher recall (>=70%), use threshold: {best_recall_70['threshold']:.3f}")
print(f"  Precision: {best_recall_70['precision']:.3f}")
print(f"  Recall:    {best_recall_70['recall']:.3f}")
print(f"  F1:        {best_recall_70['f1']:.3f}")
print(f"  Misses:    {int(best_recall_70['fn'])} (vs current {fn})")

threshold_df.to_csv(f"{OUTPUT_DIR}/threshold_sensitivity.csv", index=False)
print(f"\n   Saved: {OUTPUT_DIR}/threshold_sensitivity.csv")

# ======================== RISK SCORE DISTRIBUTION ========================

print("\n" + "=" * 80)
print("8. RISK SCORE DISTRIBUTION")
print("=" * 80)

print("\nRisk Score Statistics by Actual Class:")
print("\nGood Days (y_true=0):")
good_days = test_scores[test_scores['y_true'] == 0]['risk_score']
print(f"  Mean:   {good_days.mean():.3f}")
print(f"  Median: {good_days.median():.3f}")
print(f"  Std:    {good_days.std():.3f}")
print(f"  Min:    {good_days.min():.3f}")
print(f"  Max:    {good_days.max():.3f}")

print("\nBad Days (y_true=1):")
bad_days = test_scores[test_scores['y_true'] == 1]['risk_score']
print(f"  Mean:   {bad_days.mean():.3f}")
print(f"  Median: {bad_days.median():.3f}")
print(f"  Std:    {bad_days.std():.3f}")
print(f"  Min:    {bad_days.min():.3f}")
print(f"  Max:    {bad_days.max():.3f}")

print(f"\nSeparation (bad - good mean): {bad_days.mean() - good_days.mean():.3f}")

# ======================== ACTIONABLE INSIGHTS ========================

print("\n" + "=" * 80)
print("9. ACTIONABLE INSIGHTS")
print("=" * 80)

print("\n Key Findings:")

# Finding 1: Close misses
close_misses = fn_cases[fn_cases['risk_score'] >= 0.20]
print(f"\n1. CLOSE MISSES: {len(close_misses)} out of {len(fn_cases)} missed bad days had risk scores >= 0.20")
print(f"   -> Lowering threshold to 0.20 would catch {len(close_misses)} more bad days")

# Finding 2: Weather patterns in misses
top_diff_feature = comparison_df.iloc[0]
print(f"\n2. MISSED DAY PATTERN: Missed bad days have very different '{top_diff_feature['feature']}'")
print(
    f"   -> FN avg: {top_diff_feature['FN_mean']:.2f} vs TP avg: {top_diff_feature['TP_mean']:.2f} ({top_diff_feature['FN_vs_TP_pct']:.1f}% difference)")

# Finding 3: Category importance
top_category = category_summary.index[0]
top_category_pct = category_summary.loc[top_category, 'pct']
print(f"\n3. FEATURE IMPORTANCE: '{top_category}' features dominate ({top_category_pct:.1f}% total importance)")
weather_categories = ['Temperature', 'Humidity', 'Wind', 'Rain', 'Cloud', 'Solar', 'Weather Composite']
weather_pct = category_summary.loc[category_summary.index.isin(weather_categories), 'pct'].sum()
print(f"   -> Weather features combined: {weather_pct:.1f}% total importance")

# Finding 4: False alarm analysis
high_confidence_fp = fp_cases[fp_cases['risk_score'] >= 0.40]
print(f"\n4. FALSE ALARMS: {len(high_confidence_fp)} false alarms had high confidence (>=0.40)")
print(f"   -> These might be 'near-miss' days that were actually close to being bad")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)
print(f"\nAll results saved to: {OUTPUT_DIR}/")
print("\nGenerated files:")
print(f"  - false_negatives_detailed.csv")
print(f"  - false_positives_detailed.csv")
print(f"  - weather_pattern_comparison.csv")
print(f"  - importance_by_category.csv")
print(f"  - feature_importance_detailed.csv")
print(f"  - threshold_sensitivity.csv")