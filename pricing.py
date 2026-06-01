import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# 1. SETUP THE PRICING CONSTANTS
COST_OF_FUNDS = 0.06   # 6% baseline cost to secure capital
TARGET_MARGIN = 0.05   # 5% target profit margin for the bank
LGD = 0.80             # 80% Loss Given Default (20% recovery rate)

# 2. LOAD THE FEATURE DATA
try:
    df = pd.read_csv('feature_results.csv')
except FileNotFoundError as exc:
    raise FileNotFoundError(
        'feature_results.csv is required for pricing. Run validate_feature_sql.py first to generate it.'
    ) from exc

required_columns = [
    'region_id', 'crop_type', 'farm_size_acres', 'experience_years',
    'loan_amount', 'avg_growing_season_ndvi', 'total_growing_season_rainfall',
    'avg_growing_season_temp', 'is_defaulted'
]
missing = [c for c in required_columns if c not in df.columns]
if missing:
    raise ValueError(f'Missing required columns in feature_results.csv: {missing}')

# 3. PREPARE MODEL FEATURES
X = df[['farm_size_acres', 'experience_years', 'loan_amount',
        'avg_growing_season_ndvi', 'total_growing_season_rainfall', 'crop_type']].copy()
X = pd.get_dummies(X, columns=['crop_type'], drop_first=True)

# Ensure no missing or infinite values before training
X = X.replace([np.inf, -np.inf], np.nan).dropna()
y = df.loc[X.index, 'is_defaulted']

# 4. TRAIN A SIMPLE LOGISTIC MODEL FOR PD PREDICTION
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = LogisticRegression(solver='liblinear', max_iter=200)
model.fit(X_train, y_train)

# 5. GENERATE PREDICTED PROBABILITIES FOR PRICING
predicted_PD = model.predict_proba(X_test)[:, 1]

df_test_results = X_test.copy()
df_test_results['predicted_PD'] = predicted_PD
df_test_results['actual_default'] = y_test.values
df_test_results['loan_amount'] = X_test['loan_amount']
df_test_results['region_id'] = df.loc[X_test.index, 'region_id']
df_test_results['avg_growing_season_ndvi'] = X_test['avg_growing_season_ndvi']

# 6. THE RISK-ADJUSTED PRICING LOGIC
# Calculate Expected Loss ($EL$)
df_test_results['expected_loss'] = (
    df_test_results['predicted_PD'] *
    df_test_results['loan_amount'] *
    LGD
)

# Calculate the optimal Risk-Adjusted Interest Rate
df_test_results['risk_adjusted_rate'] = (
    COST_OF_FUNDS + TARGET_MARGIN +
    (df_test_results['expected_loss'] / df_test_results['loan_amount'])
)

# Define credit decisioning rules based on risk appetite
df_test_results['credit_decision'] = np.where(
    df_test_results['predicted_PD'] > 0.45,
    'REJECT',
    'APPROVE'
)

# 7. PORTFOLIO-LEVEL FINANCIAL IMPACT SUMMARY
portfolio_summary = df_test_results.groupby('region_id').agg(
    total_loans_requested=('loan_amount', 'count'),
    total_capital_requested=('loan_amount', 'sum'),
    loans_approved=('credit_decision', lambda x: (x == 'APPROVE').sum()),
    avg_risk_adjusted_rate=('risk_adjusted_rate', 'mean'),
    predicted_portfolio_loss=('expected_loss', 'sum')
).reset_index()

print('=' * 60)
print('ELITE FINANCIAL INSIGHT: RISK-ADJUSTED CREDIT STRATEGY BY REGION')
print('=' * 60)
print(portfolio_summary.to_string(index=False))

print('\n' + '-' * 60)
print('SAMPLE: INDIVIDUALIZED CUSTOMER PRICING ENGINE OUTPUT')
print('-' * 60)
print(df_test_results[
    ['region_id', 'avg_growing_season_ndvi', 'loan_amount', 'predicted_PD',
     'risk_adjusted_rate', 'credit_decision']
].head(5).to_string(index=False))
