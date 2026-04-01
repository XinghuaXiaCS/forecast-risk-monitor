"""
Visualization Script for Forecast Risk Model Analysis

Generates:
1. Risk score distribution by actual class
2. Feature importance by category
3. Threshold sensitivity curves
4. Weather pattern comparison for misclassifications
5. Confusion matrix heatmap
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Configuration
RISK_SCORES_PATH = "daily_risk_scores.csv"
FEATURES_PATH = "daily_risk_features.csv"
FEATURE_IMPORTANCE_PATH = "feature_importance.csv"
OUTPUT_DIR = "analysis_results"
THRESHOLD = 0.241

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

Path(OUTPUT_DIR).mkdir(exist_ok=True)

print("Generating visualizations...")

# ======================== LOAD DATA ========================

scores = pd.read_csv(RISK_SCORES_PATH)
features = pd.read_csv(FEATURES_PATH)
fi = pd.read_csv(FEATURE_IMPORTANCE_PATH)

test_scores = scores[scores['split'] == 'test'].copy()
test_scores['y_pred'] = (test_scores['risk_score'] >= THRESHOLD).astype(int)
test_scores = test_scores.merge(features, on='date', how='left')

# ======================== PLOT 1: RISK SCORE DISTRIBUTION ========================

fig, ax = plt.subplots(figsize=(12, 6))

good_days = test_scores[test_scores['y_true'] == 0]['risk_score']
bad_days = test_scores[test_scores['y_true'] == 1]['risk_score']

ax.hist(good_days, bins=30, alpha=0.6, label=f'Good Days (n={len(good_days)})',
        color='green', edgecolor='black')
ax.hist(bad_days, bins=30, alpha=0.6, label=f'Bad Days (n={len(bad_days)})',
        color='red', edgecolor='black')

ax.axvline(THRESHOLD, color='blue', linestyle='--', linewidth=2,
           label=f'Threshold = {THRESHOLD:.3f}')

ax.set_xlabel('Risk Score', fontsize=12)
ax.set_ylabel('Frequency', fontsize=12)
ax.set_title('Risk Score Distribution by Actual Class (Test Set)', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/risk_score_distribution.png', dpi=300, bbox_inches='tight')
print(f"  [OK] Saved: {OUTPUT_DIR}/risk_score_distribution.png")
plt.close()

# ======================== PLOT 2: FEATURE IMPORTANCE BY CATEGORY ========================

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
category_summary = fi.groupby('category')['importance'].sum().sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(10, 8))
category_summary.plot(kind='barh', ax=ax, color='steelblue', edgecolor='black')
ax.set_xlabel('Total Feature Importance', fontsize=12)
ax.set_ylabel('Category', fontsize=12)
ax.set_title('Feature Importance by Category', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')

# Add percentage labels
for i, v in enumerate(category_summary):
    ax.text(v + 0.005, i, f'{v*100:.1f}%', va='center', fontsize=10)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/importance_by_category.png', dpi=300, bbox_inches='tight')
print(f"  [OK] Saved: {OUTPUT_DIR}/importance_by_category.png")
plt.close()

# ======================== PLOT 3: TOP 30 FEATURES ========================

top_30 = fi.sort_values('importance', ascending=False).head(30)

fig, ax = plt.subplots(figsize=(12, 10))
colors = top_30['category'].map({
    'Temperature': 'red',
    'Humidity': 'blue',
    'Wind': 'green',
    'Rain': 'cyan',
    'Cloud': 'purple',
    'Solar': 'orange',
    'Weather Composite': 'magenta',
    'Load': 'brown',
    'Error History': 'gray',
    'Calendar': 'pink',
    'Other': 'black'
})

ax.barh(range(len(top_30)), top_30['importance'], color=colors, edgecolor='black')
ax.set_yticks(range(len(top_30)))
ax.set_yticklabels(top_30['feature'], fontsize=9)
ax.set_xlabel('Importance', fontsize=12)
ax.set_title('Top 30 Most Important Features', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')
ax.invert_yaxis()

# Add legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=color, label=cat)
                   for cat, color in zip(['Temperature', 'Humidity', 'Wind', 'Rain', 'Cloud',
                                          'Solar', 'Weather Composite', 'Load', 'Error History',
                                          'Calendar'],
                                         ['red', 'blue', 'green', 'cyan', 'purple',
                                          'orange', 'magenta', 'brown', 'gray', 'pink'])]
ax.legend(handles=legend_elements, loc='lower right', fontsize=9)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/top_30_features.png', dpi=300, bbox_inches='tight')
print(f"  [OK] Saved: {OUTPUT_DIR}/top_30_features.png")
plt.close()

# ======================== PLOT 4: THRESHOLD SENSITIVITY ========================

# Load threshold sensitivity data
threshold_df = pd.read_csv(f'{OUTPUT_DIR}/threshold_sensitivity.csv')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Left plot: Precision, Recall, F1
ax1.plot(threshold_df['threshold'], threshold_df['precision'],
         label='Precision', linewidth=2, marker='o', markersize=3)
ax1.plot(threshold_df['threshold'], threshold_df['recall'],
         label='Recall', linewidth=2, marker='s', markersize=3)
ax1.plot(threshold_df['threshold'], threshold_df['f1'],
         label='F1 Score', linewidth=2, marker='^', markersize=3)
ax1.axvline(THRESHOLD, color='red', linestyle='--', linewidth=2,
            label=f'Current ({THRESHOLD:.3f})')
ax1.set_xlabel('Threshold', fontsize=12)
ax1.set_ylabel('Score', fontsize=12)
ax1.set_title('Precision, Recall, F1 vs Threshold', fontsize=13, fontweight='bold')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)

# Right plot: FP and FN counts
ax2.plot(threshold_df['threshold'], threshold_df['fp'],
         label='False Positives', linewidth=2, marker='o', markersize=3, color='orange')
ax2.plot(threshold_df['threshold'], threshold_df['fn'],
         label='False Negatives', linewidth=2, marker='s', markersize=3, color='red')
ax2.axvline(THRESHOLD, color='blue', linestyle='--', linewidth=2,
            label=f'Current ({THRESHOLD:.3f})')
ax2.set_xlabel('Threshold', fontsize=12)
ax2.set_ylabel('Count', fontsize=12)
ax2.set_title('Error Counts vs Threshold', fontsize=13, fontweight='bold')
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/threshold_sensitivity.png', dpi=300, bbox_inches='tight')
print(f"  [OK] Saved: {OUTPUT_DIR}/threshold_sensitivity.png")
plt.close()

# ======================== PLOT 5: CONFUSION MATRIX ========================

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(test_scores['y_true'], test_scores['y_pred'])

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
            xticklabels=['Good', 'Bad'], yticklabels=['Good', 'Bad'],
            ax=ax, annot_kws={'size': 16})
ax.set_xlabel('Predicted', fontsize=12)
ax.set_ylabel('Actual', fontsize=12)
ax.set_title('Confusion Matrix (Test Set)', fontsize=14, fontweight='bold')

# Add annotations
tn, fp, fn, tp = cm.ravel()
ax.text(0.5, 0.25, f'TN\n(Correct)', ha='center', va='bottom', fontsize=10, color='green')
ax.text(1.5, 0.25, f'FP\n(False Alarm)', ha='center', va='bottom', fontsize=10, color='red')
ax.text(0.5, 1.25, f'FN\n(Miss)', ha='center', va='bottom', fontsize=10, color='red')
ax.text(1.5, 1.25, f'TP\n(Correct)', ha='center', va='bottom', fontsize=10, color='green')

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/confusion_matrix.png', dpi=300, bbox_inches='tight')
print(f"  [OK] Saved: {OUTPUT_DIR}/confusion_matrix.png")
plt.close()

# ======================== PLOT 6: WEATHER COMPARISON ========================

# Load weather pattern comparison
weather_comp = pd.read_csv(f'{OUTPUT_DIR}/weather_pattern_comparison.csv')

# Top 15 most different features
top_diff = weather_comp.head(15).copy()
top_diff = top_diff.sort_values('FN_vs_TP_pct', ascending=True)

fig, ax = plt.subplots(figsize=(12, 8))
y_pos = range(len(top_diff))

# Plot difference percentages
colors = ['red' if x < 0 else 'green' for x in top_diff['FN_vs_TP_pct']]
ax.barh(y_pos, top_diff['FN_vs_TP_pct'], color=colors, edgecolor='black', alpha=0.7)

ax.set_yticks(y_pos)
ax.set_yticklabels(top_diff['feature'], fontsize=10)
ax.set_xlabel('Difference: Missed vs Caught Bad Days (%)', fontsize=12)
ax.set_title('Weather Features: Missed Bad Days vs Caught Bad Days',
             fontsize=14, fontweight='bold')
ax.axvline(0, color='black', linewidth=1)
ax.grid(True, alpha=0.3, axis='x')

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='red', alpha=0.7, label='Lower in missed days'),
    Patch(facecolor='green', alpha=0.7, label='Higher in missed days')
]
ax.legend(handles=legend_elements, loc='best', fontsize=10)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/weather_pattern_comparison.png', dpi=300, bbox_inches='tight')
print(f"  [OK] Saved: {OUTPUT_DIR}/weather_pattern_comparison.png")
plt.close()

# ======================== PLOT 7: RISK SCORE TIMELINE ========================

fig, ax = plt.subplots(figsize=(14, 6))

# Plot all test scores
test_scores_sorted = test_scores.sort_values('date')
dates = pd.to_datetime(test_scores_sorted['date'].astype(str), format='%Y%m%d')

# Plot by actual class
good_mask = test_scores_sorted['y_true'] == 0
bad_mask = test_scores_sorted['y_true'] == 1

ax.scatter(dates[good_mask], test_scores_sorted[good_mask]['risk_score'],
           c='green', alpha=0.5, s=30, label='Good Days')
ax.scatter(dates[bad_mask], test_scores_sorted[bad_mask]['risk_score'],
           c='red', alpha=0.7, s=50, label='Bad Days', marker='x')

ax.axhline(THRESHOLD, color='blue', linestyle='--', linewidth=2,
           label=f'Threshold = {THRESHOLD:.3f}')

ax.set_xlabel('Date', fontsize=12)
ax.set_ylabel('Risk Score', fontsize=12)
ax.set_title('Risk Score Timeline (Test Set)', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/risk_score_timeline.png', dpi=300, bbox_inches='tight')
print(f"  [OK] Saved: {OUTPUT_DIR}/risk_score_timeline.png")
plt.close()

print("\n[OK] All visualizations generated successfully!")
print(f"\nFiles saved to: {OUTPUT_DIR}/")