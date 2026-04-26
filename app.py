import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Health Insurance Predictor AI", page_icon="⚕️", layout="wide")

# --- CUSTOM CSS ---
st.markdown("""
    <style>
    .main { background-color: #f4f6f9; }
    .stMetric { background-color: white; padding: 15px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
    .header-text { color: #1E3A8A; font-weight: 700; }
    </style>
    """, unsafe_allow_html=True)

# --- LOAD ASSETS ---
@st.cache_resource
def load_model():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('encoders.pkl', 'rb') as f:
        encoders = pickle.load(f)
    return model, encoders

try:
    model, encoders = load_model()
except Exception as e:
    st.error("⚠️ Model files not found. Please run 'train_model.py' first.")
    st.stop()

# --- SIDEBAR INTERFACE ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2966/2966327.png", width=100)
st.sidebar.title("Patient Profile")
st.sidebar.markdown("Adjust the parameters below to see real-time estimates.")

age = st.sidebar.slider("Age", 18, 100, 30)
sex = st.sidebar.selectbox("Gender", encoders['sex_list'])
bmi = st.sidebar.slider("BMI (Body Mass Index)", 15.0, 50.0, 24.5, help="Normal BMI is between 18.5 and 24.9")
children = st.sidebar.selectbox("Number of Dependents (Children)", [0, 1, 2, 3, 4, 5])
smoker = st.sidebar.radio("Smoking Habit", encoders['smoker_list'])
region = st.sidebar.selectbox("Residential Region", encoders['region_list'])

# --- MAIN DASHBOARD ---
st.markdown("<h1 class='header-text'>⚕️ AI-Powered Premium Estimator</h1>", unsafe_allow_html=True)
st.write("Welcome to the Medical Insurance Forecasting System. This tool uses a customized Machine Learning (Linear Regression) algorithm to evaluate your demographic and health data to predict your expected annual insurance charge in Indian Rupees (₹).")

# Create Navigation Tabs
tab1, tab2 = st.tabs(["📊 Prediction Dashboard", "🧠 How It Works (Flowchart)"])

with tab1:
    col1, col2 = st.columns([1, 1.5])
    
    with col1:
        st.subheader("Health Risk Indicators")
        
        # Percentage / Progress Bars for Risk Factors
        st.write("**Age Factor**")
        age_risk = int((age / 100) * 100)
        st.progress(age_risk, text=f"{age_risk}% of maximum age tier")
        
        st.write("**BMI Factor**")
        # Normalize BMI for progress bar (assuming 50 is max extreme risk)
        bmi_risk = min(int((bmi / 50) * 100), 100)
        st.progress(bmi_risk, text=f"{bmi_risk}% risk level (Ideal is ~45%)")
        
        st.info(f"**Selected Profile:** {age} yr old {sex}, Smoker: {smoker}, Region: {region}")
        
        predict_btn = st.button("Generate Final Estimate 🚀", use_container_width=True, type="primary")

    with col2:
        if predict_btn:
            with st.spinner("Analyzing parameters through Neural matrices..."):
                # Encode Data
                sex_enc = encoders['le_sex'].transform([sex])[0]
                smoker_enc = encoders['le_smoker'].transform([smoker])[0]
                region_enc = encoders['le_region'].transform([region])[0]
                
                # Predict
                input_data = np.array([[age, sex_enc, bmi, children, smoker_enc, region_enc]])
                prediction = max(5000, model.predict(input_data)[0]) # Set floor value to 5k INR
                
                # Interactive Plotly Gauge Chart
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = prediction,
                    number = {'prefix': "₹", 'valueformat': ",.0f"},
                    title = {'text': "Estimated Annual Premium (INR)", 'font': {'size': 24}},
                    gauge = {
                        'axis': {'range': [None, 4000000], 'tickwidth': 1, 'tickcolor': "darkblue"},
                        'bar': {'color': "#1E3A8A"},
                        'bgcolor': "white",
                        'borderwidth': 2,
                        'bordercolor': "gray",
                        'steps': [
                            {'range': [0, 500000], 'color': "#A7F3D0"},    # Green/Low
                            {'range': [500000, 1500000], 'color': "#FDE68A"}, # Yellow/Med
                            {'range': [1500000, 4000000], 'color': "#FECACA"} # Red/High
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': prediction}
                    }
                ))
                
                fig.update_layout(margin=dict(l=20, r=20, t=50, b=20), height=400)
                st.plotly_chart(fig, use_container_width=True)
                
                # Metric Cards
                m1, m2 = st.columns(2)
                m1.metric("Predicted Estimate", f"₹ {int(prediction):,}")
                m2.metric("Monthly Breakdown", f"₹ {int(prediction/12):,} / month")

with tab2:
    st.subheader("System Architecture")
    st.write("This diagram illustrates how your inputs flow through the Machine Learning backend to generate the final prediction.")
    
    # Interactive Mermaid Flowchart natively supported by Streamlit Markdown
    st.markdown("""
    ```mermaid
    graph TD;
        A[User Interface] -->|Inputs parameters| B(Data Preprocessing Engine);
        B -->|Label Encoding Text to Numbers| C{Linear Regression Model};
        C -->|Mathematical Prediction| D[Estimated Charge USD];
        D -->|Currency Conversion x83| E[Final Estimate INR ₹];
        E -->|Plotly Rendering| F((Interactive Dashboard));
        
        style A fill:#e0f2fe,stroke:#0284c7,stroke-width:2px;
        style C fill:#fef08a,stroke:#ca8a04,stroke-width:2px;
        style F fill:#dcfce3,stroke:#16a34a,stroke-width:2px;
    ```
    """)
    
st.markdown("---")
st.caption("Developed using Python, Scikit-Learn, and Streamlit. For educational ML purposes.")