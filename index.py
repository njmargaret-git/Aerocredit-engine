import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Set random seed for reproducibility
np.random.seed(42)

num_farmers = 1000
years = [2023, 2024, 2025]
regions = ['Region_East', 'Region_West', 'Region_North', 'Region_South']
crops = ['Maize', 'Wheat', 'Coffee', 'Rice']

# ==========================================
# 1. GENERATE DIM_FARMERS
# ==========================================
farmer_ids = [f"FARM_{i:04d}" for i in range(1, num_farmers + 1)]

dim_farmers = pd.DataFrame({
    'farmer_id': farmer_ids,
    'region_id': np.random.choice(regions, size=num_farmers, p=[0.3, 0.25, 0.25, 0.20]),
    'farm_size_acres': np.round(np.random.uniform(2.0, 25.0, size=num_farmers), 1),
    'crop_type': np.random.choice(crops, size=num_farmers, p=[0.4, 0.3, 0.2, 0.1]),
    'experience_years': np.random.randint(2, 20, size=num_farmers)
})

# ==========================================
# 2. GENERATE FACT_WEATHER_DAILY
# ==========================================
start_date = datetime(2023, 1, 1)
end_date = datetime(2025, 12, 31)
date_range = pd.date_range(start_date, end_date, freq='D')

weather_records = []
for region in regions:
    # Introduce a regional climate shock in 2024 for Region_East (Drought simulation)
    for date in date_range:
        month = date.month
        is_2024_drought = (date.year == 2024 and region == 'Region_East')
        
        # Base weather logic (Seasonal rainfall)
        if month in [3, 4, 5, 10, 11]:  # Rainy seasons
            base_rain = np.random.uniform(5.0, 15.0) if not is_2024_drought else np.random.uniform(1.0, 4.0)
            base_ndvi = np.random.uniform(0.6, 0.85) if not is_2024_drought else np.random.uniform(0.3, 0.5)
        else:  # Dry seasons
            base_rain = np.random.uniform(0.0, 3.0)
            base_ndvi = np.random.uniform(0.4, 0.6) if not is_2024_drought else np.random.uniform(0.25, 0.4)
            
        weather_records.append({
            'region_id': region,
            'date': date,
            'rainfall_mm': np.round(base_rain, 2),
            'temp_celsius': np.round(np.random.uniform(18.0, 32.0), 1),
            'ndvi_score': np.round(base_ndvi, 2)
})

fact_weather_daily = pd.DataFrame(weather_records)
# Ensure date is a proper datetime column and keep a year lookup for risk aggregation
fact_weather_daily['weather_year'] = fact_weather_daily['date'].dt.year

# ==========================================
# 3. GENERATE FACT_LOANS (With Climate-Driven Defaults)
# ==========================================
# Aggregate weather to a seasonal/annual level per region to calculate risk coefficients
regional_risk = fact_weather_daily.groupby(['region_id', 'weather_year']).agg({
    'rainfall_mm': 'mean',
    'ndvi_score': 'mean'
}).reset_index()

loan_records = []
loan_id_counter = 1

for _, farmer in dim_farmers.iterrows():
    for year in years:
        loan_id = f"LN_{loan_id_counter:05d}"
        disbursement_date = datetime(year, 4, 15)  # Planting season loan
        
        # Determine loan size based on farm size and crop type cost profile
        crop_multiplier = {'Maize': 150, 'Wheat': 200, 'Coffee': 350, 'Rice': 250}
        loan_amount = int(farmer['farm_size_acres'] * crop_multiplier[farmer['crop_type']])
        
        # Fetch the weather performance for this farmer's region this year
        stats_row = regional_risk[
            (regional_risk['region_id'] == farmer['region_id']) &
            (regional_risk['weather_year'] == year)
        ]
        if stats_row.empty:
            raise ValueError(f"Missing weather risk data for {farmer['region_id']} in {year}")
        stats = stats_row.iloc[0]
        
        # Calculate Default Probability
        # Base probability is 5%. If NDVI is low (drought), probability increases drastically.
        base_prob = 0.05
        if stats['ndvi_score'] < 0.45:
            base_prob += 0.35  # Severe climate penalty
        if farmer['experience_years'] < 5:
            base_prob += 0.05  # Lack of experience penalty
            
        # Determine status based on probability
        status = np.random.choice(['Paid', 'Defaulted'], p=[1 - min(base_prob, 0.95), min(base_prob, 0.95)])
        
        amount_repaid = loan_amount if status == 'Paid' else int(loan_amount * np.random.uniform(0.0, 0.3))
        
        loan_records.append({
            'loan_id': loan_id,
            'farmer_id': farmer['farmer_id'],
            'disbursement_date': disbursement_date,
            'loan_amount': loan_amount,
            'amount_repaid': amount_repaid,
            'status': status
        })
        loan_id_counter += 1

fact_loans = pd.DataFrame(loan_records)

# Save to CSV for the portfolio pipeline
dim_farmers.to_csv('dim_farmers.csv', index=False)
fact_weather_daily.to_csv('fact_weather_daily.csv', index=False)
fact_loans.to_csv('fact_loans.csv', index=False)

print("✅ Data successfully generated and saved to CSVs!")
print(f"Total Farmers: {len(dim_farmers)} | Total Loan Records: {len(fact_loans)} | Total Weather Rows: {len(fact_weather_daily)}")