"""
Feature Engineering: Grocery Store Location Prediction
Creates 4 key indices: EHI, MSR, CNS, AGI

Input: cleaned_data_california_final.csv
Output: data_with_features.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')


# =============================================================================
# 1. LOAD CLEANED DATA
# =============================================================================

df = pd.read_csv('cleaned_data_california_final.csv')
print(f"Loaded {len(df):,} census tracts\n")

# =============================================================================
# 2. ECONOMIC HEALTH INDEX (EHI)
# =============================================================================
print("Creating Economic Health Index (EHI)...")

# Component 1: Normalized poverty (1 - poverty rate as decimal)
df['poverty_component'] = 1 - (df['tract_poverty_rate'] / 100)

# Component 2: Unemployment proxy - use county uninsured rate as proxy
# (Higher uninsured often correlates with unemployment)
df['employment_component'] = 1 - (df['county_uninsured_pct'] / 100)

# Component 3: Income percentile (normalize tract income to 0-1 scale)
df['income_percentile'] = (df['tract_median_income'] - df['tract_median_income'].min()) / \
                           (df['tract_median_income'].max() - df['tract_median_income'].min())

# Calculate EHI
df['EHI'] = (df['poverty_component'] * 0.4 +
             df['employment_component'] * 0.3 +
             df['income_percentile'] * 0.3)

# Scale to 0-100
df['EHI'] = (df['EHI'] * 100).round(2)

print(f"  EHI range: {df['EHI'].min():.2f} - {df['EHI'].max():.2f}")
print(f"  EHI mean: {df['EHI'].mean():.2f}")

# =============================================================================
# 3. MARKET SATURATION RATIO (MSR)
# =============================================================================
print("\nCreating Market Saturation Ratio (MSR)...")

# Estimate existing stores based on inverse of food desert status and low access
# Tracts with low food desert indicators likely have more stores
# Use a proxy: Tracts with low access have fewer stores

# Calculate store density proxy
# Areas with high access (low pct_low_access) = more stores
# Assume 1 store per 5000 people in well-served areas, fewer in food deserts

df['estimated_stores'] = np.where(
    df['is_food_desert'] == 1,
    df['tract_population'] / 15000,  # Food deserts: 1 store per 15k people
    np.where(
        df['pct_low_access_1_mile'] > 50,
        df['tract_population'] / 10000,  # Medium access: 1 per 10k
        df['tract_population'] / 5000     # Good access: 1 per 5k
    )
)

# Calculate ideal stores (1 per 5000 people)
df['ideal_stores'] = df['tract_population'] / 5000

# Market Saturation Ratio
df['MSR'] = df['estimated_stores'] / df['ideal_stores']
df['MSR'] = df['MSR'].clip(upper=5)  # Cap extreme values

# Scale inverse for scoring (lower MSR = better opportunity)
# Convert to 0-100 scale where higher = less saturated = better
df['MSR_score'] = ((1 - df['MSR'].clip(0, 1)) * 100).round(2)

print(f"  MSR range: {df['MSR'].min():.2f} - {df['MSR'].max():.2f}")
print(f"  MSR_score mean: {df['MSR_score'].mean():.2f}")

# =============================================================================
# 4. COMMUNITY NEED SCORE (CNS)
# =============================================================================
print("\nCreating Community Need Score (CNS)...")

# Normalize components to 0-1 scale
df['obesity_norm'] = df['county_obesity_pct'] / 100
df['diabetes_norm'] = df['county_diabetes_pct'] / 100
df['poverty_norm'] = df['tract_poverty_rate'] / 100
df['distance_norm'] = df['pct_low_access_1_mile'] / 100

# Calculate CNS
df['CNS'] = (df['obesity_norm'] * 0.35 +
             df['diabetes_norm'] * 0.35 +
             df['poverty_norm'] * 0.20 +
             df['distance_norm'] * 0.10)

# Scale to 0-100
df['CNS'] = (df['CNS'] * 100).round(2)

print(f"  CNS range: {df['CNS'].min():.2f} - {df['CNS'].max():.2f}")
print(f"  CNS mean: {df['CNS'].mean():.2f}")

# =============================================================================
# 5. ACCESS GAP INDEX (AGI)
# =============================================================================
print("\nCreating Access Gap Index (AGI)...")

# Component 1: Distance proxy (use % low access at 1 mile)
df['distance_proxy'] = df['pct_low_access_1_mile']

# Component 2: Vehicle access factor
df['vehicle_factor'] = 1 + (df['pct_no_vehicle_half_mile'] / 100)

# Calculate AGI
df['AGI'] = df['distance_proxy'] * df['vehicle_factor']

# Scale to 0-100
max_agi = df['AGI'].quantile(0.99)  # Use 99th percentile to avoid extreme outliers
df['AGI'] = ((df['AGI'] / max_agi) * 100).clip(upper=100).round(2)

print(f"  AGI range: {df['AGI'].min():.2f} - {df['AGI'].max():.2f}")
print(f"  AGI mean: {df['AGI'].mean():.2f}")

# =============================================================================
# 6. CLEAN UP AND SELECT FINAL COLUMNS
# =============================================================================
print("\nFinalizing dataset...")

# Keep original columns + engineered features
final_columns = [
    # Identifiers
    'census_tract', 'state', 'county', 'county_fips', 'is_urban',
    'latitude', 'longitude',

    # Demographics
    'tract_population', 'tract_housing_units', 'tract_median_income', 'tract_poverty_rate',
    'county_population', 'county_median_income', 'county_poverty_rate',

    # Food Access
    'is_food_desert', 'is_low_income_tract', 'pct_low_access_half_mile',
    'pct_low_access_1_mile', 'pct_no_vehicle_half_mile', 'tract_snap_households',

    # Health
    'county_obesity_pct', 'county_diabetes_pct', 'county_poor_health_pct', 'county_uninsured_pct',

    # Engineered Features
    'EHI', 'MSR', 'MSR_score', 'CNS', 'AGI'
]

df_final = df[final_columns].copy()

# =============================================================================
# 7. SAVE OUTPUT
# =============================================================================

output_file = 'data_with_features.csv'
df_final.to_csv(output_file, index=False)

print(f"\n{'='*80}")
print(f"FEATURE ENGINEERING COMPLETE")
print(f"{'='*80}")
print(f"\nOutput: {output_file}")
print(f"  - Rows: {len(df_final):,}")
print(f"  - Columns: {len(df_final.columns)}")
print(f"  - Original features: {len(final_columns) - 5}")
print(f"  - Engineered features: 5 (EHI, MSR, MSR_score, CNS, AGI)")

# =============================================================================
# 8. FEATURE STATISTICS
# =============================================================================

print(f"\n{'='*80}")
print("ENGINEERED FEATURES SUMMARY")
print(f"{'='*80}")

feature_stats = df_final[['EHI', 'MSR_score', 'CNS', 'AGI']].describe()
print("\n", feature_stats.round(2))

# Correlation matrix
print(f"\n{'='*80}")
print("FEATURE CORRELATIONS")
print(f"{'='*80}")
corr_features = ['EHI', 'MSR_score', 'CNS', 'AGI', 'tract_poverty_rate',
                 'county_obesity_pct', 'is_food_desert']
corr_matrix = df_final[corr_features].corr()
print("\n", corr_matrix.round(3))

# =============================================================================
# 9. VISUALIZATIONS
# =============================================================================

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Engineered Features - Distribution Analysis', fontsize=16, fontweight='bold')

# EHI distribution
axes[0, 0].hist(df_final['EHI'], bins=50, edgecolor='black', alpha=0.7, color='green')
axes[0, 0].axvline(df_final['EHI'].mean(), color='red', linestyle='--',
                   label=f'Mean: {df_final["EHI"].mean():.1f}')
axes[0, 0].set_xlabel('Economic Health Index (EHI)')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].set_title('EHI Distribution\n(Higher = Better Business Viability)')
axes[0, 0].legend()

# MSR_score distribution
axes[0, 1].hist(df_final['MSR_score'], bins=50, edgecolor='black', alpha=0.7, color='blue')
axes[0, 1].axvline(df_final['MSR_score'].mean(), color='red', linestyle='--',
                   label=f'Mean: {df_final["MSR_score"].mean():.1f}')
axes[0, 1].set_xlabel('Market Saturation Score')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].set_title('MSR Score Distribution\n(Higher = Less Saturated)')
axes[0, 1].legend()

# CNS distribution
axes[0, 2].hist(df_final['CNS'], bins=50, edgecolor='black', alpha=0.7, color='orange')
axes[0, 2].axvline(df_final['CNS'].mean(), color='red', linestyle='--',
                   label=f'Mean: {df_final["CNS"].mean():.1f}')
axes[0, 2].set_xlabel('Community Need Score (CNS)')
axes[0, 2].set_ylabel('Frequency')
axes[0, 2].set_title('CNS Distribution\n(Higher = Greater Need)')
axes[0, 2].legend()

# AGI distribution
axes[1, 0].hist(df_final['AGI'], bins=50, edgecolor='black', alpha=0.7, color='purple')
axes[1, 0].axvline(df_final['AGI'].mean(), color='red', linestyle='--',
                   label=f'Mean: {df_final["AGI"].mean():.1f}')
axes[1, 0].set_xlabel('Access Gap Index (AGI)')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].set_title('AGI Distribution\n(Higher = Worse Access)')
axes[1, 0].legend()

# EHI vs CNS scatter
axes[1, 1].scatter(df_final['EHI'], df_final['CNS'], alpha=0.3, c='coral', edgecolors='black')
axes[1, 1].set_xlabel('Economic Health Index (EHI)')
axes[1, 1].set_ylabel('Community Need Score (CNS)')
axes[1, 1].set_title('EHI vs CNS\n(Business Viability vs Social Need)')

# Feature correlation heatmap
corr_subset = df_final[['EHI', 'MSR_score', 'CNS', 'AGI']].corr()
im = axes[1, 2].imshow(corr_subset, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
axes[1, 2].set_xticks(range(len(corr_subset.columns)))
axes[1, 2].set_yticks(range(len(corr_subset.columns)))
axes[1, 2].set_xticklabels(corr_subset.columns, rotation=45, ha='right')
axes[1, 2].set_yticklabels(corr_subset.columns)
axes[1, 2].set_title('Feature Correlations')

# Add correlation values
for i in range(len(corr_subset)):
    for j in range(len(corr_subset)):
        text = axes[1, 2].text(j, i, f'{corr_subset.iloc[i, j]:.2f}',
                              ha='center', va='center',
                              color='white' if abs(corr_subset.iloc[i, j]) > 0.5 else 'black',
                              fontweight='bold')

plt.colorbar(im, ax=axes[1, 2])

plt.tight_layout()
plt.savefig('feature_engineering_analysis.png', dpi=300, bbox_inches='tight')
print(f"\nVisualization saved: feature_engineering_analysis.png")

# =============================================================================
# 10. IDENTIFY TOP OPPORTUNITIES
# =============================================================================

print(f"\n{'='*80}")
print("TOP 10 TRACTS BY EACH METRIC")
print(f"{'='*80}")

print("\nHIGHEST EHI (Best Business Viability):")
top_ehi = df_final.nlargest(10, 'EHI')[['census_tract', 'county', 'EHI', 'tract_median_income']]
print(top_ehi.to_string(index=False))

print("\n\nHIGHEST MSR_score (Least Saturated Markets):")
top_msr = df_final.nlargest(10, 'MSR_score')[['census_tract', 'county', 'MSR_score', 'is_food_desert']]
print(top_msr.to_string(index=False))

print("\n\nHIGHEST CNS (Greatest Community Need):")
top_cns = df_final.nlargest(10, 'CNS')[['census_tract', 'county', 'CNS', 'tract_poverty_rate']]
print(top_cns.to_string(index=False))

print("\n\nHIGHEST AGI (Worst Access - Highest Need):")
top_agi = df_final.nlargest(10, 'AGI')[['census_tract', 'county', 'AGI', 'pct_low_access_1_mile']]
print(top_agi.to_string(index=False))
