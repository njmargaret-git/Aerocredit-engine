WITH loan_features AS (
    -- Step 1: Bring in farmer attributes and join them to their respective loans
    SELECT 
        l.loan_id,
        l.farmer_id,
        f.region_id,
        f.crop_type,
        f.farm_size_acres,
        f.experience_years,
        l.disbursement_date,
        l.loan_amount,
        l.amount_repaid,
        -- Convert status to a binary target variable for risk modeling (1 = Defaulted, 0 = Paid)
        CASE WHEN l.status = 'Defaulted' THEN 1 ELSE 0 END AS is_defaulted
    FROM fact_loans l
    JOIN dim_farmers f ON l.farmer_id = f.farmer_id
),

seasonal_weather AS (
    -- Step 2: Aggregate daily weather for the fixed 90-day window after each disbursement
    SELECT
        lf.loan_id,
        AVG(fw.ndvi_score) AS avg_growing_season_ndvi,
        SUM(fw.rainfall_mm) AS total_growing_season_rainfall,
        AVG(fw.temp_celsius) AS avg_growing_season_temp
    FROM loan_features lf
    JOIN fact_weather_daily fw
        ON fw.region_id = lf.region_id
        AND fw."date" >= lf.disbursement_date
        AND fw."date" < lf.disbursement_date + INTERVAL '90' DAY
    GROUP BY lf.loan_id
)

-- Step 3: Combine loan records with the fixed-window climate conditions
SELECT 
    lf.loan_id,
    lf.farmer_id,
    lf.region_id,
    lf.crop_type,
    lf.farm_size_acres,
    lf.experience_years,
    lf.loan_amount,
    w.avg_growing_season_ndvi,
    w.total_growing_season_rainfall,
    w.avg_growing_season_temp,
    lf.amount_repaid,
    lf.is_defaulted
FROM loan_features lf
LEFT JOIN seasonal_weather w 
    ON lf.loan_id = w.loan_id
ORDER BY lf.loan_id;

