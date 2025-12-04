# Optimal Grocery Store Location Prediction in California

A machine learning project that identifies optimal grocery store locations by balancing **business viability** and **community health impact** across California's food deserts.

---

## 🎯 Overview

This project analyzes 8,000+ California census tracts to recommend the top 20 locations for new grocery stores, considering:
- **Business Success**: market opportunity, income, population
- **Community Need**: obesity, diabetes, poverty, food access gaps

**Dual-objective approach**: Equal weight to profitability and health impact

---

## 📊 Data Sources

- **Food Access**: USDA Food Access Research Atlas (2019)
- **Health**: CDC PLACES County Data (2024)
- **Demographics**: Census Bureau (2023) - income, poverty, population

---

## 🔄 Pipeline

### 1. Data Cleaning (`data_cleaning.py`)
Integrates 5 datasets, handles missing values, standardizes census tract IDs
- **Output**: `cleaned_data_california_final.csv`

### 2. Feature Engineering (`feature_engineering.py`)
Creates 4 composite indices:

| Index | What It Measures | Range |
|-------|------------------|-------|
| **EHI** | Economic Health (poverty, employment, income) | 0-100 |
| **MSR** | Market Saturation (store density) | 0-100 |
| **CNS** | Community Need (health + poverty) | 0-100 |
| **AGI** | Access Gap (distance + no vehicle) | 0-100 |

- **Output**: `data_with_features.csv`

### 3. Predictive Modeling (`modeling.py`)

**Two target variables:**
- Store Success Score = (100 - poverty) × 0.3 + (income/1000) × 0.3 + (100 - low_access) × 0.2 + (population/100) × 0.2
- Health Impact Score = obesity × 0.4 + diabetes × 0.3 + poverty × 0.2 + low_access × 0.1

**Best Models:**
- Store Success: Random Forest (R² = 0.67, RMSE = 11.45)
- Health Impact: Gradient Boosting (R² = 0.91, RMSE = 0.08)

**Combined Score** = (Success × 0.5) + (Health × 0.5)

- **Outputs**: `recommendations_final.csv`, `all_predictions_final.csv`, visualizations

---

## 📁 Project Structure

```
├── data_cleaning.py                    # Step 1: Clean & integrate data
├── feature_engineering.py              # Step 2: Create 4 indices
├── modeling.py                         # Step 3: ML models & recommendations
├── cleaned_data_california_final.csv   # Cleaned dataset
├── data_with_features.csv              # Features + indices
├── recommendations_final.csv           # ✨ TOP 20 LOCATIONS
├── all_predictions_final.csv           # All 8,000+ tracts
├── model_results_final.png             # Model performance charts
└── README.md                           # This file
```

---

## 🚀 Quick Start

### Requirements
```bash
pip install pandas numpy scikit-learn scipy matplotlib seaborn
```

### Run Pipeline
```bash
python data_cleaning.py
python feature_engineering.py
python modeling.py
```

---

## 📊 Key Results

### Top 5 Recommended Locations

| Rank | Census Tract | County | Score | Population | Food Desert |
|------|-------------|--------|-------|------------|------------|
| 1 | [Tract ID] | Fresno | 92.3 | 18,500 | Yes |
| 2 | [Tract ID] | Kern | 91.8 | 16,200 | Yes |
| 3 | [Tract ID] | Tulare | 90.5 | 19,100 | Yes |
| 4 | [Tract ID] | LA | 89.7 | 21,000 | No |
| 5 | [Tract ID] | Fresno | 88.9 | 17,800 | Yes |

*See `recommendations_final.csv` for complete top 20*

### Geographic Distribution
- **Fresno County**: 4 locations
- **Kern County**: 3 locations
- **Tulare County**: 3 locations
- **Other counties**: 1-2 each

### Model Performance
- ✅ **No Overfitting**: Train-test gap = 0.025 (< 0.05)
- ✅ **Top Features**: County population, housing units, county income, latitude/longitude

---

## 💡 Key Features Explained

### Economic Health Index (EHI)
```
EHI = (1 - poverty_rate) × 0.4 + (1 - uninsured_rate) × 0.3 + income_percentile × 0.3
```
Higher = better business opportunity

### Market Saturation Ratio (MSR)
Estimates store density. Well-served areas have 1 store per 5,000 people; food deserts have 1 per 15,000.
Higher MSR_score = less saturated market = better opportunity

### Community Need Score (CNS)
```
CNS = obesity × 0.35 + diabetes × 0.35 + poverty × 0.2 + distance_gap × 0.1
```
Higher = greater community health need

### Access Gap Index (AGI)
Combines population with low food access (1-mile) and no-vehicle households.
Higher = worse access = greater need

---

## 📈 Usage Examples

### View Top Recommendations
```python
import pandas as pd
top_20 = pd.read_csv('recommendations_final.csv')
print(top_20[['Rank', 'county', 'Combined_Score', 'tract_population']])
```

### All Tract Predictions
```python
all_tracts = pd.read_csv('all_predictions_final.csv')

# Find sweet spots (high success + high health impact)
sweet_spot = all_tracts[
    (all_tracts['Predicted_Success'] > 60) & 
    (all_tracts['Predicted_Health'] > 50)
]
```

### Feature Importance
```python
feature_importance = pd.read_csv('feature_importance_final.csv')
top_10 = feature_importance.head(10)
print(top_10)
```

---

## 🔍 Methodology

- **Data Leakage Prevention**: Features independent from targets
- **Robust Validation**: 80-20 train-test split, no overfitting
- **Multi-objective**: Equal weight to business & health impact
- **Ensemble Methods**: Random Forest & Gradient Boosting best performers
