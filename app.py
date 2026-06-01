import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.api as sm
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split

# Force wide mode and set a dark/clean financial theme canvas
st.set_page_config(page_title="AeroCredit Engine", layout="wide", initial_sidebar_state="collapsed")

# Custom CSS injection to create a premium, minimalist neo-banking card style
st.markdown("""
    <style>
    .reportview-container { background: #0f1116; }
    .metric-card {
        background-color: #161920;
        border-radius: 12px;
        padding: 24px;
        border: 1px solid #262932;
        text-align: center;
    }
    .status-approved {
        background-color: rgba(46, 204, 113, 0.1);
        border: 2px solid #2ecc71;
        color: #2ecc71;
        border-radius: 8px;
        padding: 15px;
        text-align: center;
        font-weight: bold;
        font-size: 20px;
    }
    .status-rejected {
        background-color: rgba(231, 76, 60, 0.1);
        border: 2px solid #e74c3c;
        color: #e74c3c;
        border-radius: 8px;
        padding: 15px;
        text-align: center;
        font-weight: bold;
        font-size: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# =========================================================================
# BACKGROUND DATA ENGINE (Cached for performance)
# =========================================================================
@st.cache_data
def load_and_prep_data():
    df_farmers = pd.read_csv('dim_farmers.csv')
    df_weather = pd.read_csv('fact_weather_daily.csv')
    df_loans = pd.read_csv('fact_loans.csv')

    df_weather['year'] = pd.to_datetime(df_weather['date']).dt.year
    df_weather['month'] = pd.to_datetime(df_weather['date']).dt.month
    seasonal_weather = df_weather[df_weather['month'].isin([4,5,6,7])].groupby(['region_id', 'year']).agg(
        avg_growing_season_ndvi=('ndvi_score', 'mean'),
        total_growing_season_rainfall=('rainfall_mm', 'sum')
    ).reset_index()

    df_loans['loan_year'] = pd.to_datetime(df_loans['disbursement_date']).dt.year
    df = df_loans.merge(df_farmers, on='farmer_id').merge(
        seasonal_weather, left_on=['region_id', 'loan_year'], right_on=['region_id', 'year']
    )
    df['is_defaulted'] = df['status'].apply(lambda x: 1 if x == 'Defaulted' else 0)
    return df

df = load_and_prep_data()

# Back-end statistical model preparation
X = df[['farm_size_acres', 'experience_years', 'loan_amount', 'avg_growing_season_ndvi', 'total_growing_season_rainfall', 'crop_type']].copy()
X = pd.get_dummies(X, columns=['crop_type'], drop_first=True, dtype=int)
y = df['is_defaulted']
X = sm.add_constant(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
model = sm.Logit(y_train, X_train).fit(disp=0)

# =========================================================================
# FRONT-END MODERN FINTECH APP INTERFACE
# =========================================================================
st.title("⚡ A E R O C R E D I T")
st.markdown("##### SATELLITE RADAR UNDERWRITING ENGINE")
st.write("---")

# Split the application into two clean, asymmetric sections (Control Panel vs Data Visuals)
left_control_panel, right_visual_canvas = st.columns([1, 2], gap="large")

with left_control_panel:
    st.markdown("### 🎛️ Underwriting Inputs")
    st.write("Simulate environmental conditions to generate an instant risk score.")
    
    # Clean, intuitive inputs grouped clearly
    with st.container():
        st.markdown("#### **Farmer Profile**")
        crop = st.selectbox("Crop Variety", options=['Maize', 'Wheat', 'Coffee', 'Rice'])
        farm_size = st.slider("Total Acreage (Acres)", 2.0, 25.0, 12.0, step=0.5)
        exp_years = st.slider("Years in Operation", 2, 20, 10)
        
    st.write("---")
    
    with st.container():
        st.markdown("#### **Satellite Crop Vitality Observations**")
        # Direct explanation simplified to "Crop Health Status" instead of dry academic acronyms
        ndvi_input = st.slider("Live Crop Health Index (NDVI Status)", 0.20, 0.90, 0.72, step=0.01)
        rain_input = st.slider("Seasonal Moisture Metrics (mm)", 50.0, 600.0, 420.0, step=10.0)

    # Dynamic calculation of financial allocation based on inputs
    crop_multiplier = {'Maize': 150, 'Wheat': 200, 'Coffee': 350, 'Rice': 250}
    loan_amt = int(farm_size * crop_multiplier[crop])

# =========================================================================
# LIVE REAL-TIME CALCULATION PIPELINE
# =========================================================================
sim_data = {
    'const': 1.0,
    'farm_size_acres': farm_size,
    'experience_years': exp_years,
    'loan_amount': loan_amt,
    'avg_growing_season_ndvi': ndvi_input,
    'total_growing_season_rainfall': rain_input,
    'crop_type_Maize': 1.0 if crop == 'Maize' else 0.0,
    'crop_type_Rice': 1.0 if crop == 'Rice' else 0.0,
    'crop_type_Wheat': 1.0 if crop == 'Wheat' else 0.0
}
feature_vector = pd.Series(sim_data)[X_train.columns]
log_odds = np.dot(feature_vector, model.params)
predicted_PD = 1 / (1 + np.exp(-log_odds))

# Risk pricing transformations
COST_OF_FUNDS = 0.06
TARGET_MARGIN = 0.05
LGD = 0.80
expected_loss = predicted_PD * loan_amt * LGD
risk_adjusted_interest_rate = COST_OF_FUNDS + TARGET_MARGIN + (expected_loss / loan_amt)

# =========================================================================
# VISUAL CANVAS (The "Instagram" Effect: Clean Data, Zero Fluff)
# =========================================================================
with right_visual_canvas:
    
    # 1. Clear, unmistakable visual execution flag
    st.markdown("### 🏦 Operational Status")
    if predicted_PD > 0.40:
        st.markdown('<div class="status-rejected">⚠️ CREDIT BLOCK: CLIMATE RISK BOUNDARY OVERSTEPPED</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-approved">✅ SECURE FOR ISSUANCE: CREDIT HEALTH APPROVED</div>', unsafe_allow_html=True)
        
    st.write("##")

    # 2. Key Metric Cards Matrix
    col_m1, col_m2, col_m3 = st.columns(3)
    
    with col_m1:
        st.markdown(f"""
        <div class="metric-card">
            <p style="color: #8a8f9d; font-size: 14px; margin-bottom: 4px;">RECOMMENDED PRINCIPAL</p>
            <h2 style="color: #ffffff; margin: 0; font-size: 32px;">${loan_amt:,}</h2>
        </div>
        """, unsafe_allow_html=True)
        
    with col_m2:
        rate_display = f"{(risk_adjusted_interest_rate * 100):.2f}%" if predicted_PD <= 0.40 else "HOLD"
        st.markdown(f"""
        <div class="metric-card">
            <p style="color: #8a8f9d; font-size: 14px; margin-bottom: 4px;">RISK-ADJUSTED RATE</p>
            <h2 style="color: #ffffff; margin: 0; font-size: 32px;">{rate_display}</h2>
        </div>
        """, unsafe_allow_html=True)
        
    with col_m3:
        st.markdown(f"""
        <div class="metric-card">
            <p style="color: #8a8f9d; font-size: 14px; margin-bottom: 4px;">EXPECTED LIQUID LOSS</p>
            <h2 style="color: #ffffff; margin: 0; font-size: 32px;">${expected_loss:.2f}</h2>
        </div>
        """, unsafe_allow_html=True)

    st.write("##")
    
    # 3. Premium Data Visualizations: Dynamic Needle Gauge Gauge
    st.markdown("### 🧭 Risk Evaluation Gauge")
    
    # Map raw probability to a premium chart visualizer
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = predicted_PD * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        number = {'suffix': "%", 'font': {'color': "#ffffff", 'size': 50}},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#8a8f9d"},
            'bar': {'color': "#e74c3c" if predicted_PD > 0.40 else "#2ecc71"},
            'bgcolor': "#161920",
            'borderwidth': 2,
            'bordercolor': "#262932",
            'steps': [
                {'range': [0, 20], 'color': 'rgba(46, 204, 113, 0.1)'},
                {'range': [20, 40], 'color': 'rgba(241, 196, 15, 0.1)'},
                {'range': [40, 100], 'color': 'rgba(231, 76, 60, 0.1)'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 40
            }
        }
    ))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': "#ffffff", 'family': "Arial"},
        height=320,
        margin=dict(l=20, r=20, t=30, b=20)
    )
    
    st.plotly_chart(fig, use_container_width=True)