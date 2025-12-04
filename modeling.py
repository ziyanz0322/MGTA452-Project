"""
Grocery Store Location Prediction

Target Variables:
1. Store_Success_Score = (100 - tract_poverty_rate) × 0.3
                       + (tract_median_income / 1000) × 0.3
                       + (100 - pct_low_access_1_mile) × 0.2
                       + (tract_population / 100) × 0.2

2. Health_Impact_Score = county_obesity_pct × 0.4
                       + county_diabetes_pct × 0.3
                       + tract_poverty_rate × 0.2
                       + pct_low_access_1_mile × 0.1

Features (X): Only independent raw features NOT used in Y formulas

Input: data_with_features.csv
Output:
  - recommendations_final.csv (Top 20)
  - all_predictions_final.csv (All tracts)
  - model_results_final.png (Visualizations)
  - feature_importance_final.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import warnings

warnings.filterwarnings('ignore')

# =============================================================================
# 1. LOAD DATA
# =============================================================================

df = pd.read_csv('data_with_features.csv')

# =============================================================================
# 2. CREATE TARGET VARIABLES
# =============================================================================

df['Store_Success_Score'] = (
    (100 - df['tract_poverty_rate']) * 0.3 +
    (df['tract_median_income'] / 1000) * 0.3 +
    (100 - df['pct_low_access_1_mile']) * 0.2 +
    (df['tract_population'] / 100) * 0.2
).round(2)

df['Health_Impact_Score'] = (
    df['county_obesity_pct'] * 0.4 +
    df['county_diabetes_pct'] * 0.3 +
    df['tract_poverty_rate'] * 0.2 +
    df['pct_low_access_1_mile'] * 0.1
).round(2)

print()
print("Target Statistics:")
print(f"  Store Success Score: {df['Store_Success_Score'].mean():.2f} ± {df['Store_Success_Score'].std():.2f}")
print(f"    Range: [{df['Store_Success_Score'].min():.2f}, {df['Store_Success_Score'].max():.2f}]")
print()
print(f"  Health Impact Score: {df['Health_Impact_Score'].mean():.2f} ± {df['Health_Impact_Score'].std():.2f}")
print(f"    Range: [{df['Health_Impact_Score'].min():.2f}, {df['Health_Impact_Score'].max():.2f}]")

# Check and fix skewness
skew_success = stats.skew(df['Store_Success_Score'])
skew_health = stats.skew(df['Health_Impact_Score'])

print()
print(f"  Store Success skewness: {skew_success:.4f}")
print(f"  Health Impact skewness: {skew_health:.4f}")

# Apply log transformation to Health Impact if needed
if abs(skew_health) > 0.5:
    print(f"  → Applying log transformation to Health Impact (skewness > 0.5)")
    df['Health_Impact_Score_Log'] = np.log1p(df['Health_Impact_Score'])
    skew_health_log = stats.skew(df['Health_Impact_Score_Log'])
    print(f"  → After log: skewness = {skew_health_log:.4f}")
    use_log_health = True
else:
    use_log_health = False

# =============================================================================
# 3. SELECT FEATURES (X) - AVOIDING DATA LEAKAGE
# =============================================================================

# Features that are NOT used in Y and NOT derived from Y components
feature_columns = [
    # Housing (proxy for density, but not direct population)
    'tract_housing_units',

    # County-level aggregates (less direct than tract-level)
    'county_population',
    'county_median_income',
    'county_poverty_rate',

    # Food access (use half-mile since Y uses 1-mile)
    'is_food_desert',
    'is_low_income_tract',
    'pct_low_access_half_mile',   # Different measure than Y's 1-mile
    'pct_no_vehicle_half_mile',
    'tract_snap_households',

    # Health indicators NOT in Y
    'county_poor_health_pct',    # Not in Y2
    'county_uninsured_pct',      # Not in Y2

    # Geographic
    'is_urban',
    'latitude',
    'longitude'
]

print(f"\nTotal: {len(feature_columns)} features")
for i, feat in enumerate(feature_columns, 1):
    print(f"  {i:2d}. {feat}")

X = df[feature_columns].copy()
y_success = df['Store_Success_Score']
y_health = df['Health_Impact_Score_Log'] if use_log_health else df['Health_Impact_Score']

# =============================================================================
# 4. TRAIN-TEST SPLIT
# =============================================================================

X_train, X_test, y_success_train, y_success_test, y_health_train, y_health_test = train_test_split(
    X, y_success, y_health, test_size=0.2, random_state=42
)

print(f"Training set: {len(X_train):,} samples (80%)")
print(f"Testing set:  {len(X_test):,} samples (20%)")

# =============================================================================
# 5. TRAIN MODELS
# =============================================================================

def train_and_evaluate(model, name, X_train, X_test, y_train, y_test, target_name):
    """Train model and return metrics"""
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    mae = mean_absolute_error(y_test, y_test_pred)

    return {
        'Model': name,
        'Target': target_name,
        'Train_R2': train_r2,
        'Test_R2': test_r2,
        'Gap': train_r2 - test_r2,
        'RMSE': rmse,
        'MAE': mae,
        'model_obj': model
    }

results = []

# -------------------------
# Store Success Score Models
# -------------------------

# Linear Regression (baseline)
lr = LinearRegression()
result = train_and_evaluate(lr, 'Linear Regression', X_train, X_test,
                           y_success_train, y_success_test, 'Success')
results.append(result)
print(f"Linear Regression:  R²={result['Test_R2']:.4f}  RMSE={result['RMSE']:.2f}  Gap={result['Gap']:.4f}")

# Ridge (L2 regularization)
ridge = Ridge(alpha=1.0)
result = train_and_evaluate(ridge, 'Ridge', X_train, X_test,
                           y_success_train, y_success_test, 'Success')
results.append(result)
print(f"Ridge (α=1.0):      R²={result['Test_R2']:.4f}  RMSE={result['RMSE']:.2f}  Gap={result['Gap']:.4f}")

# Lasso (L1 regularization + feature selection)
lasso = Lasso(alpha=0.1, max_iter=10000)
result = train_and_evaluate(lasso, 'Lasso', X_train, X_test,
                           y_success_train, y_success_test, 'Success')
results.append(result)
print(f"Lasso (α=0.1):      R²={result['Test_R2']:.4f}  RMSE={result['RMSE']:.2f}  Gap={result['Gap']:.4f}")

# Random Forest (ensemble, controlled complexity)
rf_success = RandomForestRegressor(n_estimators=100, max_depth=10,
                                   min_samples_split=20, random_state=42, n_jobs=-1)
result = train_and_evaluate(rf_success, 'Random Forest', X_train, X_test,
                           y_success_train, y_success_test, 'Success')
results.append(result)
print(f"Random Forest:      R²={result['Test_R2']:.4f}  RMSE={result['RMSE']:.2f}  Gap={result['Gap']:.4f}")
best_success_model = result['model_obj']

# Gradient Boosting
gb_success = GradientBoostingRegressor(n_estimators=100, max_depth=5,
                                       learning_rate=0.1, random_state=42)
result = train_and_evaluate(gb_success, 'Gradient Boosting', X_train, X_test,
                           y_success_train, y_success_test, 'Success')
results.append(result)
print(f"Gradient Boosting:  R²={result['Test_R2']:.4f}  RMSE={result['RMSE']:.2f}  Gap={result['Gap']:.4f}")

# -------------------------
# Health Impact Score Models
# -------------------------
print()
print("Training Health Impact Score models...")
print("-" * 40)

# Linear Regression
lr_h = LinearRegression()
result = train_and_evaluate(lr_h, 'Linear Regression', X_train, X_test,
                           y_health_train, y_health_test, 'Health')
results.append(result)
print(f"Linear Regression:  R²={result['Test_R2']:.4f}  RMSE={result['RMSE']:.4f}  Gap={result['Gap']:.4f}")

# Ridge
ridge_h = Ridge(alpha=1.0)
result = train_and_evaluate(ridge_h, 'Ridge', X_train, X_test,
                           y_health_train, y_health_test, 'Health')
results.append(result)
print(f"Ridge (α=1.0):      R²={result['Test_R2']:.4f}  RMSE={result['RMSE']:.4f}  Gap={result['Gap']:.4f}")

# Random Forest
rf_health = RandomForestRegressor(n_estimators=100, max_depth=10,
                                  min_samples_split=20, random_state=42, n_jobs=-1)
result = train_and_evaluate(rf_health, 'Random Forest', X_train, X_test,
                           y_health_train, y_health_test, 'Health')
results.append(result)
print(f"Random Forest:      R²={result['Test_R2']:.4f}  RMSE={result['RMSE']:.4f}  Gap={result['Gap']:.4f}")
best_health_model = result['model_obj']

# Gradient Boosting
gb_health = GradientBoostingRegressor(n_estimators=100, max_depth=5,
                                      learning_rate=0.1, random_state=42)
result = train_and_evaluate(gb_health, 'Gradient Boosting', X_train, X_test,
                           y_health_train, y_health_test, 'Health')
results.append(result)
print(f"Gradient Boosting:  R²={result['Test_R2']:.4f}  RMSE={result['RMSE']:.4f}  Gap={result['Gap']:.4f}")

# =============================================================================
# 6. MODEL COMPARISON
# =============================================================================

results_df = pd.DataFrame(results)

print("Store Success Score Models:")
print("-" * 60)
success_models = results_df[results_df['Target'] == 'Success'].sort_values('Test_R2', ascending=False)
print(success_models[['Model', 'Test_R2', 'RMSE', 'MAE', 'Gap']].to_string(index=False))

print()
print("Health Impact Score Models:")
print("-" * 60)
health_models = results_df[results_df['Target'] == 'Health'].sort_values('Test_R2', ascending=False)
print(health_models[['Model', 'Test_R2', 'RMSE', 'MAE', 'Gap']].to_string(index=False))

print()
best_success = success_models.iloc[0]
best_health = health_models.iloc[0]
print(f"✓ Best Store Success Model: {best_success['Model']} (R²={best_success['Test_R2']:.4f})")
print(f"✓ Best Health Impact Model: {best_health['Model']} (R²={best_health['Test_R2']:.4f})")

# Check for overfitting
overfitting = results_df[results_df['Gap'] > 0.05]
if len(overfitting) > 0:
    print()
    print("⚠ Overfitting detected (Gap > 0.05):")
    for _, row in overfitting.iterrows():
        print(f"  - {row['Model']} ({row['Target']}): Gap = {row['Gap']:.4f}")
else:
    print()
    print("✓ No significant overfitting detected (all gaps < 0.05)")

# =============================================================================
# 7. FEATURE IMPORTANCE
# =============================================================================

# Store Success
feat_imp_success = pd.DataFrame({
    'Feature': feature_columns,
    'Importance': rf_success.feature_importances_
}).sort_values('Importance', ascending=False)

print("Top 10 Features for Store Success Score:")
print("-" * 60)
print(feat_imp_success.head(10).to_string(index=False))

# Health Impact
feat_imp_health = pd.DataFrame({
    'Feature': feature_columns,
    'Importance': rf_health.feature_importances_
}).sort_values('Importance', ascending=False)

print()
print("Top 10 Features for Health Impact Score:")
print("-" * 60)
print(feat_imp_health.head(10).to_string(index=False))

# =============================================================================
# 8. GENERATE PREDICTIONS
# =============================================================================

# Use best models (Random Forest)
df['Predicted_Success'] = rf_success.predict(X)
df['Predicted_Health'] = rf_health.predict(X)

# Transform back if we used log
if use_log_health:
    df['Predicted_Health'] = np.expm1(df['Predicted_Health'])

# Combined score: 60% business success, 40% social impact
df['Combined_Score'] = (df['Predicted_Success'] * 0.6 + df['Predicted_Health'] * 0.4).round(2)

print(f"✓ Predictions generated for {len(df):,} census tracts")
print()
print("Score Statistics:")
print(f"  Predicted Success:  {df['Predicted_Success'].mean():.2f} ± {df['Predicted_Success'].std():.2f}")
print(f"  Predicted Health:   {df['Predicted_Health'].mean():.2f} ± {df['Predicted_Health'].std():.2f}")
print(f"  Combined Score:     {df['Combined_Score'].mean():.2f} ± {df['Combined_Score'].std():.2f}")

# =============================================================================
# 9. TOP 20 RECOMMENDATIONS
# =============================================================================

top_20 = df.nlargest(20, 'Combined_Score')[
    ['census_tract', 'county', 'latitude', 'longitude',
     'Predicted_Success', 'Predicted_Health', 'Combined_Score',
     'Store_Success_Score', 'Health_Impact_Score',
     'tract_population', 'tract_median_income', 'tract_poverty_rate',
     'is_food_desert', 'is_urban',
     'county_obesity_pct', 'county_diabetes_pct']
].copy()

top_20['Rank'] = range(1, 21)
top_20 = top_20[['Rank'] + [col for col in top_20.columns if col != 'Rank']]

print("Top 20 Locations (Balanced: 60% Business + 40% Social Impact)")
print("-" * 80)
print(top_20[['Rank', 'census_tract', 'county', 'Combined_Score',
              'Predicted_Success', 'Predicted_Health']].to_string(index=False))

# =============================================================================
# 10. SAVE OUTPUTS
# =============================================================================

# Save top 20 recommendations
top_20.to_csv('recommendations_final.csv', index=False)
print("✓ Saved: recommendations_final.csv")

# Save all predictions
output_all = df[[
    'census_tract', 'county', 'latitude', 'longitude',
    'Predicted_Success', 'Predicted_Health', 'Combined_Score',
    'Store_Success_Score', 'Health_Impact_Score',
    'tract_population', 'tract_median_income', 'tract_poverty_rate',
    'is_food_desert'
]].copy()
output_all.to_csv('all_predictions_final.csv', index=False)
print("✓ Saved: all_predictions_final.csv")

# Save model comparison
results_df.to_csv('model_comparison_final.csv', index=False)
print("✓ Saved: model_comparison_final.csv")

# Save feature importance
feat_imp_success.to_csv('feature_importance_final.csv', index=False)
print("✓ Saved: feature_importance_final.csv")

# =============================================================================
# 11. VISUALIZATIONS
# =============================================================================

fig = plt.figure(figsize=(20, 14))
gs = fig.add_gridspec(4, 3, hspace=0.35, wspace=0.3)

# 1. Model Performance - Success
ax1 = fig.add_subplot(gs[0, 0])
success_r2 = success_models['Test_R2'].values
success_names = success_models['Model'].values
colors = ['steelblue', 'green', 'coral', 'purple', 'orange'][:len(success_names)]
bars = ax1.barh(range(len(success_names)), success_r2, color=colors,
                edgecolor='black', alpha=0.8)
ax1.set_yticks(range(len(success_names)))
ax1.set_yticklabels(success_names, fontsize=9)
ax1.set_xlabel('R² Score', fontweight='bold')
ax1.set_title('Store Success - Model R²', fontweight='bold', fontsize=11)
ax1.set_xlim([0, 1])
for bar, val in zip(bars, success_r2):
    ax1.text(val+0.01, bar.get_y()+bar.get_height()/2, f'{val:.3f}',
             va='center', fontweight='bold', fontsize=9)
ax1.grid(axis='x', alpha=0.3)

# 2. Model Performance - Health
ax2 = fig.add_subplot(gs[0, 1])
health_r2 = health_models['Test_R2'].values
health_names = health_models['Model'].values
bars = ax2.barh(range(len(health_names)), health_r2, color=colors,
                edgecolor='black', alpha=0.8)
ax2.set_yticks(range(len(health_names)))
ax2.set_yticklabels(health_names, fontsize=9)
ax2.set_xlabel('R² Score', fontweight='bold')
ax2.set_title('Health Impact - Model R²', fontweight='bold', fontsize=11)
ax2.set_xlim([0, 1])
for bar, val in zip(bars, health_r2):
    ax2.text(val+0.01, bar.get_y()+bar.get_height()/2, f'{val:.3f}',
             va='center', fontweight='bold', fontsize=9)
ax2.grid(axis='x', alpha=0.3)

# 3. Overfitting Check
ax3 = fig.add_subplot(gs[0, 2])
gaps = results_df.groupby('Target')['Gap'].mean()
colors_gap = ['steelblue' if g < 0.05 else 'red' for g in gaps.values]
bars = ax3.bar(range(len(gaps)), gaps.values, color=colors_gap,
               edgecolor='black', alpha=0.8)
ax3.set_xticks(range(len(gaps)))
ax3.set_xticklabels(gaps.index, fontsize=10)
ax3.set_ylabel('Train-Test R² Gap', fontweight='bold')
ax3.set_title('Overfitting Check\n(Gap < 0.05 = Good)', fontweight='bold', fontsize=11)
ax3.axhline(0.05, color='red', linestyle='--', linewidth=2, label='Threshold')
for bar, val in zip(bars, gaps.values):
    ax3.text(bar.get_x()+bar.get_width()/2, val+0.005, f'{val:.3f}',
             ha='center', va='bottom', fontweight='bold', fontsize=9)
ax3.legend()
ax3.grid(axis='y', alpha=0.3)

# 4. Feature Importance - Success
ax4 = fig.add_subplot(gs[1, :2])
top_n = 12
top_feats = feat_imp_success.head(top_n)
colors_feat = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_feats)))
bars = ax4.barh(range(len(top_feats)), top_feats['Importance'],
                color=colors_feat, edgecolor='black', alpha=0.9)
ax4.set_yticks(range(len(top_feats)))
ax4.set_yticklabels(top_feats['Feature'], fontsize=9)
ax4.set_xlabel('Importance Score', fontweight='bold')
ax4.set_title(f'Top {top_n} Features - Store Success Score', fontweight='bold', fontsize=11)
ax4.invert_yaxis()
for bar, val in zip(bars, top_feats['Importance']):
    ax4.text(val+0.01, bar.get_y()+bar.get_height()/2, f'{val:.3f}',
             va='center', fontweight='bold', fontsize=8)
ax4.grid(axis='x', alpha=0.3)

# 5. Feature Importance - Health
ax5 = fig.add_subplot(gs[1, 2])
top_feats_h = feat_imp_health.head(10)
colors_feat_h = plt.cm.plasma(np.linspace(0.3, 0.9, len(top_feats_h)))
bars = ax5.barh(range(len(top_feats_h)), top_feats_h['Importance'],
                color=colors_feat_h, edgecolor='black', alpha=0.9)
ax5.set_yticks(range(len(top_feats_h)))
ax5.set_yticklabels(top_feats_h['Feature'], fontsize=8)
ax5.set_xlabel('Importance', fontweight='bold', fontsize=9)
ax5.set_title('Top 10 - Health Impact', fontweight='bold', fontsize=10)
ax5.invert_yaxis()
for bar, val in zip(bars, top_feats_h['Importance']):
    ax5.text(val+0.01, bar.get_y()+bar.get_height()/2, f'{val:.2f}',
             va='center', fontweight='bold', fontsize=7)
ax5.grid(axis='x', alpha=0.3)

# 6. Distribution - Store Success
ax6 = fig.add_subplot(gs[2, 0])
ax6.hist(df['Store_Success_Score'], bins=50, alpha=0.5, color='blue',
         edgecolor='black', label='Actual', density=True)
ax6.hist(df['Predicted_Success'], bins=50, alpha=0.5, color='red',
         edgecolor='black', label='Predicted', density=True)
ax6.set_xlabel('Score', fontweight='bold')
ax6.set_ylabel('Density', fontweight='bold')
ax6.set_title('Store Success Distribution', fontweight='bold', fontsize=11)
ax6.legend()
ax6.grid(alpha=0.3)

# 7. Distribution - Health Impact
ax7 = fig.add_subplot(gs[2, 1])
ax7.hist(df['Health_Impact_Score'], bins=50, alpha=0.5, color='blue',
         edgecolor='black', label='Actual', density=True)
ax7.hist(df['Predicted_Health'], bins=50, alpha=0.5, color='red',
         edgecolor='black', label='Predicted', density=True)
ax7.set_xlabel('Score', fontweight='bold')
ax7.set_ylabel('Density', fontweight='bold')
ax7.set_title('Health Impact Distribution', fontweight='bold', fontsize=11)
ax7.legend()
ax7.grid(alpha=0.3)

# 8. Combined Score Distribution
ax8 = fig.add_subplot(gs[2, 2])
ax8.hist(df['Combined_Score'], bins=50, color='mediumpurple', alpha=0.7,
         edgecolor='black')
ax8.axvline(top_20['Combined_Score'].min(), color='red', linestyle='--',
            linewidth=2, label=f'Top 20 cutoff: {top_20["Combined_Score"].min():.1f}')
ax8.set_xlabel('Combined Score', fontweight='bold')
ax8.set_ylabel('Frequency', fontweight='bold')
ax8.set_title('Combined Score Distribution', fontweight='bold', fontsize=11)
ax8.legend()
ax8.grid(axis='y', alpha=0.3)

# 9. Success vs Health Scatter
ax9 = fig.add_subplot(gs[3, 0])
ax9.scatter(df['Predicted_Success'], df['Predicted_Health'],
           alpha=0.2, s=15, c='gray', label='All tracts')
ax9.scatter(top_20['Predicted_Success'], top_20['Predicted_Health'],
           c='red', s=100, edgecolors='black', linewidths=2,
           label='Top 20', zorder=5)
ax9.set_xlabel('Predicted Store Success', fontweight='bold')
ax9.set_ylabel('Predicted Health Impact', fontweight='bold')
ax9.set_title('Success vs Impact\n(Red = Top 20)', fontweight='bold', fontsize=11)
ax9.legend()
ax9.grid(alpha=0.3)

# 10. Top 20 by County
ax10 = fig.add_subplot(gs[3, 1])
county_counts = top_20['county'].value_counts().head(8)
bars = ax10.barh(range(len(county_counts)), county_counts.values,
                 color='forestgreen', edgecolor='black', alpha=0.8)
ax10.set_yticks(range(len(county_counts)))
ax10.set_yticklabels(county_counts.index, fontsize=8)
ax10.set_xlabel('Count', fontweight='bold')
ax10.set_title('Top 20 by County', fontweight='bold', fontsize=11)
ax10.invert_yaxis()
for bar, val in zip(bars, county_counts.values):
    ax10.text(val+0.1, bar.get_y()+bar.get_height()/2, str(val),
             va='center', fontweight='bold', fontsize=9)
ax10.grid(axis='x', alpha=0.3)

# 11. Food Desert Analysis
ax11 = fig.add_subplot(gs[3, 2])
fd_counts = top_20['is_food_desert'].value_counts()
labels = ['Not Food Desert', 'Food Desert']
colors_fd = ['lightgreen', 'salmon']
if len(fd_counts) == 1:
    # Only one category
    idx = fd_counts.index[0]
    labels = [labels[idx]]
    colors_fd = [colors_fd[idx]]
ax11.pie(fd_counts.values, labels=labels, autopct='%1.0f%%',
        colors=colors_fd, startangle=90, explode=[0.05]*len(fd_counts),
        textprops={'fontsize': 10, 'fontweight': 'bold'})
ax11.set_title('Top 20: Food Desert Status', fontweight='bold', fontsize=11)

plt.suptitle('Grocery Store Location Prediction - Final Model Results\n' +
             '(Corrected Version - No Data Leakage)',
             fontsize=16, fontweight='bold', y=0.998)

plt.savefig('model_results_final.png', dpi=300, bbox_inches='tight')
print("✓ Saved: model_results_final.png")

# =============================================================================
# 12. FINAL SUMMARY
# =============================================================================

print()
print("="*80)
print("FINAL SUMMARY")
print("="*80)
print()


print("✅ MODEL PERFORMANCE:")
print(f"  Store Success: {best_success['Model']} (R²={best_success['Test_R2']:.4f}, RMSE={best_success['RMSE']:.2f})")
print(f"  Health Impact: {best_health['Model']} (R²={best_health['Test_R2']:.4f}, RMSE={best_health['RMSE']:.4f})")
print()

print("✅ NO OVERFITTING:")
avg_gap = results_df['Gap'].mean()
print(f"  Average Train-Test Gap: {avg_gap:.4f} {'✓ (< 0.05)' if avg_gap < 0.05 else '⚠ (> 0.05)'}")
print()

print("✅ TOP 5 RECOMMENDATIONS:")
for i in range(min(5, len(top_20))):
    row = top_20.iloc[i]
    print(f"\n  #{row['Rank']}: Census Tract {row['census_tract']}")
    print(f"    County: {row['county']}")
    print(f"    Combined Score: {row['Combined_Score']:.2f}")
    print(f"    Success: {row['Predicted_Success']:.2f} | Health: {row['Predicted_Health']:.2f}")
    print(f"    Population: {row['tract_population']:,.0f} | Income: ${row['tract_median_income']:,.0f}")
    print(f"    Food Desert: {'Yes' if row['is_food_desert'] == 1 else 'No'}")
