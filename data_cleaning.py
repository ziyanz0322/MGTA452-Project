"""
Grocery Store Location Prediction - California Data Cleaning
Final Version - Streamlined

Output: cleaned_data_california_final.csv (with coordinates)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import warnings

warnings.filterwarnings('ignore')

print("Starting California data cleaning...\n")

# =============================================================================
# 1. LOAD AND FILTER DATA
# =============================================================================

# Load datasets
food_access = pd.read_csv('2019 Food Access Research Atlas Data/Food Access Research Atlas.csv', low_memory=False)
health_data = pd.read_csv('PLACES__Local_Data_for_Better_Health,_County_Data_2024_release_20251116.csv', low_memory=False)
income_data = pd.read_csv('Median Household Income 2023.csv')
population_data = pd.read_csv('Total Population 2023.csv')
poverty_data = pd.read_csv('Poverty Status in the Past 12 Months by Sex by Age/Poverty Status in the Past 12 Months by Sex by Age.csv')

# Filter for California only
food_access = food_access[food_access['State'] == 'California'].copy()
health_data = health_data[health_data['StateDesc'] == 'California'].copy()
income_data = income_data[income_data['geoid'].str.startswith('05000US06')].copy()
population_data = population_data[population_data['geoid'].str.startswith('05000US06')].copy()
poverty_data = poverty_data[poverty_data['geoid'].str.startswith('05000US06')].copy()

print(f"Loaded {len(food_access):,} CA census tracts")

# =============================================================================
# 2. CLEAN FOOD ACCESS DATA
# =============================================================================

# Standardize Census Tract ID
food_access['CensusTract'] = food_access['CensusTract'].astype(str).str.zfill(11)
food_access['county_fips'] = food_access['CensusTract'].str[:5]

# Fill missing values
food_access['PovertyRate'] = food_access.groupby('State')['PovertyRate'].transform(lambda x: x.fillna(x.median()))
food_access['MedianFamilyIncome'] = food_access.groupby('State')['MedianFamilyIncome'].transform(lambda x: x.fillna(x.median()))
share_cols = [col for col in food_access.columns if 'share' in col.lower()]
food_access[share_cols] = food_access[share_cols].fillna(0)

# Remove duplicates
food_access = food_access.drop_duplicates(subset=['CensusTract'])

# =============================================================================
# 3. CLEAN HEALTH DATA
# =============================================================================

# Filter key health metrics
key_measures = ['Obesity among adults', 'Diagnosed diabetes among adults',
                'Frequent physical distress among adults',
                'Current lack of health insurance among adults aged 18-64 years']
health_filtered = health_data[health_data['Measure'].isin(key_measures)].copy()
health_filtered = health_filtered[health_filtered['Data_Value_Type'].isin(['Age-adjusted prevalence', 'Crude prevalence'])]

# Create measure mapping
measure_map = {
    'Obesity among adults': 'Obesity_Pct',
    'Diagnosed diabetes among adults': 'Diabetes_Pct',
    'Frequent physical distress among adults': 'Poor_Physical_Health_Pct',
    'Current lack of health insurance among adults aged 18-64 years': 'Uninsured_Pct'
}
health_filtered['Measure_Short'] = health_filtered['Measure'].map(measure_map)

# Pivot to wide format
health_wide = health_filtered[['StateDesc', 'LocationName', 'Measure_Short', 'Data_Value', 'Geolocation']].copy()
health_wide = health_wide.drop_duplicates(subset=['LocationName', 'Measure_Short'])
health_wide = health_wide.pivot_table(
    index=['StateDesc', 'LocationName', 'Geolocation'],
    columns='Measure_Short',
    values='Data_Value',
    aggfunc='first'
).reset_index()
health_wide.columns.name = None

# Extract coordinates from Geolocation
def parse_geolocation(geo_str):
    if pd.isna(geo_str):
        return None, None
    match = re.search(r'POINT \(([^ ]+) ([^ ]+)\)', str(geo_str))
    if match:
        return float(match.group(2)), float(match.group(1))  # lat, lon
    return None, None

health_wide[['latitude', 'longitude']] = health_wide['Geolocation'].apply(
    lambda x: pd.Series(parse_geolocation(x))
)

# Prepare for merge
health_wide['county'] = health_wide['LocationName'].str.strip() + ' County'
for metric in ['Obesity_Pct', 'Diabetes_Pct', 'Poor_Physical_Health_Pct', 'Uninsured_Pct']:
    if metric in health_wide.columns:
        health_wide[metric] = health_wide.groupby('StateDesc')[metric].transform(lambda x: x.fillna(x.median()))

# =============================================================================
# 4. CLEAN DEMOGRAPHIC DATA
# =============================================================================

# Income
income_data.columns = ['geoid', 'name', 'median_income', 'median_income_error']
income_data['county_fips'] = income_data['geoid'].str.replace('05000US', '')

# Population
population_data.columns = ['geoid', 'name', 'total_population', 'population_error']
population_data['county_fips'] = population_data['geoid'].str.replace('05000US', '')

# Poverty
poverty_data = poverty_data[['geoid', 'name', 'B17001001', 'B17001002']].copy()
poverty_data.columns = ['geoid', 'name', 'total_for_poverty', 'below_poverty']
poverty_data['county_fips'] = poverty_data['geoid'].str.replace('05000US', '')
poverty_data['poverty_rate'] = (poverty_data['below_poverty'] / poverty_data['total_for_poverty'] * 100).round(2)

# Merge demographics
demo_merged = income_data[['county_fips', 'name', 'median_income']].merge(
    population_data[['county_fips', 'total_population']], on='county_fips', how='outer'
).merge(
    poverty_data[['county_fips', 'poverty_rate']], on='county_fips', how='outer'
)
demo_merged['county'] = demo_merged['name'].str.split(', ').str[0].str.replace(' County', '') + ' County'

# =============================================================================
# 5. MERGE ALL DATA
# =============================================================================

# Merge demographics with health
demo_health = demo_merged.merge(
    health_wide[['county', 'Obesity_Pct', 'Diabetes_Pct', 'Poor_Physical_Health_Pct',
                 'Uninsured_Pct', 'latitude', 'longitude']],
    on='county',
    how='left'
)

# Merge with food access
final_merged = food_access.merge(demo_health, on='county_fips', how='left', suffixes=('', '_county'))

# =============================================================================
# 6. SELECT AND RENAME COLUMNS
# =============================================================================

final_columns = {
    'CensusTract': 'census_tract',
    'State': 'state',
    'County': 'county',
    'county_fips': 'county_fips',
    'Urban': 'is_urban',
    'Pop2010': 'tract_population',
    'OHU2010': 'tract_housing_units',
    'PovertyRate': 'tract_poverty_rate',
    'MedianFamilyIncome': 'tract_median_income',
    'LowIncomeTracts': 'is_low_income_tract',
    'LILATracts_1And10': 'is_food_desert',
    'lapophalfshare': 'pct_low_access_half_mile',
    'lapop1share': 'pct_low_access_1_mile',
    'lahunvhalfshare': 'pct_no_vehicle_half_mile',
    'TractSNAP': 'tract_snap_households',
    'total_population': 'county_population',
    'median_income': 'county_median_income',
    'poverty_rate': 'county_poverty_rate',
    'Obesity_Pct': 'county_obesity_pct',
    'Diabetes_Pct': 'county_diabetes_pct',
    'Poor_Physical_Health_Pct': 'county_poor_health_pct',
    'Uninsured_Pct': 'county_uninsured_pct',
    'latitude': 'latitude',
    'longitude': 'longitude'
}

# Select only existing columns
available_columns = {k: v for k, v in final_columns.items() if k in final_merged.columns}
cleaned_data = final_merged[list(available_columns.keys())].copy()
cleaned_data.rename(columns=available_columns, inplace=True)

# =============================================================================
# 7. SAVE OUTPUT
# =============================================================================

output_file = 'cleaned_data_california_final.csv'
cleaned_data.to_csv(output_file, index=False)

print(f"\n{'='*80}")
print(f"CLEANING COMPLETE")
print(f"{'='*80}")
print(f"\nOutput: {output_file}")
print(f"  - Rows: {len(cleaned_data):,}")
print(f"  - Columns: {len(cleaned_data.columns)}")
print(f"  - Census Tracts: {cleaned_data['census_tract'].nunique():,}")
print(f"  - Counties: {cleaned_data['county_fips'].nunique()}")
print(f"  - Food Deserts: {cleaned_data['is_food_desert'].sum():,} ({cleaned_data['is_food_desert'].mean()*100:.1f}%)")
print(f"  - Missing Coordinates: {cleaned_data['latitude'].isna().sum()}")

print(f"\nColumns ({len(cleaned_data.columns)}):")
for i, col in enumerate(cleaned_data.columns, 1):
    print(f"  {i:2d}. {col}")

# =============================================================================
# 8. CREATE SUMMARY VISUALIZATION
# =============================================================================

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('California Grocery Store Location Data - Summary', fontsize=16, fontweight='bold')

# Food desert distribution
food_desert_counts = cleaned_data['is_food_desert'].value_counts()
axes[0, 0].pie(food_desert_counts, labels=['Not Food Desert', 'Food Desert'],
               autopct='%1.1f%%', startangle=90, colors=['lightgreen', 'salmon'])
axes[0, 0].set_title('Food Desert Distribution')

# Poverty rate distribution
axes[0, 1].hist(cleaned_data['tract_poverty_rate'].dropna(), bins=50, edgecolor='black', alpha=0.7, color='steelblue')
axes[0, 1].axvline(cleaned_data['tract_poverty_rate'].median(), color='red', linestyle='--',
                   label=f"Median: {cleaned_data['tract_poverty_rate'].median():.1f}%")
axes[0, 1].set_xlabel('Poverty Rate (%)')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].set_title('Tract Poverty Rate Distribution')
axes[0, 1].legend()

# Obesity vs Diabetes
axes[0, 2].scatter(cleaned_data['county_obesity_pct'], cleaned_data['county_diabetes_pct'],
                   alpha=0.5, c='coral', edgecolors='black')
axes[0, 2].set_xlabel('County Obesity %')
axes[0, 2].set_ylabel('County Diabetes %')
axes[0, 2].set_title('Obesity vs Diabetes by County')

# Income distribution
axes[1, 0].hist(cleaned_data['tract_median_income'].dropna(), bins=50, edgecolor='black', alpha=0.7, color='gold')
axes[1, 0].set_xlabel('Median Income ($)')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].set_title('Tract Median Income Distribution')

# Low access population
axes[1, 1].hist(cleaned_data['pct_low_access_1_mile'].dropna(), bins=50, edgecolor='black', alpha=0.7, color='mediumpurple')
axes[1, 1].set_xlabel('% Low Access (1 mile)')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].set_title('Low Access Population (1 mile)')

# Urban vs Rural
urban_counts = cleaned_data['is_urban'].value_counts()
bars = axes[1, 2].bar(['Rural', 'Urban'], urban_counts.values, color=['green', 'blue'],
                      edgecolor='black', alpha=0.7)
axes[1, 2].set_ylabel('Number of Tracts')
axes[1, 2].set_title('Urban vs Rural Tracts')
for i, (bar, v) in enumerate(zip(bars, urban_counts.values)):
    axes[1, 2].text(bar.get_x() + bar.get_width()/2, v, f'{v:,}',
                    ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('data_summary_final.png', dpi=300, bbox_inches='tight')
print(f"\nVisualization saved: data_summary_final.png")
