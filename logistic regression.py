import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

# 1. LOAD DATA
# Use the saved SQL result directly; feature_results.csv is required.
try:
    df = pd.read_csv('feature_results.csv')
except FileNotFoundError as exc:
    raise FileNotFoundError(
        'feature_results.csv is required. Run validate_feature_sql.py or generate the SQL result first.'
    ) from exc

# =========================================================================
# 2. FEATURE SELECTION & PREPARATION
# =========================================================================
# Drop identifiers and non-numeric columns for modeling, encode crop types
X = df[['farm_size_acres', 'experience_years', 'loan_amount', 
        'avg_growing_season_ndvi', 'total_growing_season_rainfall', 'crop_type']].copy()

X = pd.get_dummies(X, columns=['crop_type'], drop_first=True, dtype=int)
y = df['is_defaulted']

# Add a constant term (intercept) which statsmodels requires for Logistic Regression
X = sm.add_constant(X)

# Split into Train and Test sets (80% / 20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# =========================================================================
# 3. TRAIN THE REGULATORY-GRADE LOGISTIC REGRESSION MODEL
# =========================================================================
model = sm.Logit(y_train, X_train).fit()

# =========================================================================
# 4. EXTRACT INTERPRETABLE INSIGHTS (ODDS RATIOS)
# =========================================================================
print(model.summary())

# Calculate Odds Ratios: Exp(Coefficients)
odds_ratios = np.exp(model.params)
confidence_intervals = np.exp(model.conf_int())
odds_df = pd.DataFrame({
    'Odds Ratio (Impact)': odds_ratios,
    'Lower CI (2.5%)': confidence_intervals[0],
    'Upper CI (97.5%)': confidence_intervals[1],
    'P-Value': model.pvalues
}).round(4)

print("\n" + "="*50 + "\nODDS RATIOS (Risk Multipliers)\n" + "="*50)
print(odds_df)

# Evaluate predictive strength
y_pred_proba = model.predict(X_test)
print(f"\nModel ROC-AUC Score: {roc_auc_score(y_test, y_pred_proba):.2f}")