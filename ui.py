import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import joblib
import os
import polars as pl
from datetime import datetime

# Import classes from the main system script
from src.drive_failure_system import InferencePipeline, PipelineConfig

# ──────────────────────────────────────────────────────────────────────────────
# Page Configuration & Styling
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Predictive Maintenance | YTA Initiative",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for Premium Look (Corporate Blue & Modern Dark Accents)
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .reportview-container .main .block-container {
        padding-top: 2rem;
    }
    h1 {
        color: #003366;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .stButton>button {
        background-color: #003366;
        color: white;
        border-radius: 5px;
        width: 100%;
        height: 3em;
        font-weight: bold;
    }
    .stSidebar {
        background-color: #001f3f;
        color: white;
    }
    .stSidebar [data-testid="stMarkdownContainer"] p {
        color: white;
    }
    .css-17l2puu {
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# Helper Functions
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_pipeline():
    try:
        model_path = os.path.join("models", "inference_pipeline.joblib")
        if os.path.exists(model_path):
            return joblib.load(model_path)
        return None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

def create_gauge(prob):
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = prob * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Failure Probability (%)", 'font': {'size': 24}},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "#003366"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 40], 'color': '#28a745'},
                {'range': [40, 70], 'color': '#ffc107'},
                {'range': [70, 100], 'color': '#dc3545'}],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': 60}
        }
    ))
    fig.update_layout(height=350, margin=dict(l=20, r=20, t=50, b=20))
    return fig

# ──────────────────────────────────────────────────────────────────────────────
# Header Section
# ──────────────────────────────────────────────────────────────────────────────
st.title("🛡️ AI-Powered Predictive Maintenance System")
st.markdown("### **YTA Initiative | Official Enterprise Interface**")

col1, col2, col3 = st.columns(3)
with col1:
    st.image("https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white", use_container_width=False)
with col2:
    st.image("https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white", use_container_width=False)
with col3:
    st.image("https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white", use_container_width=False)

st.divider()

# ──────────────────────────────────────────────────────────────────────────────
# Sidebar: Single Prediction
# ──────────────────────────────────────────────────────────────────────────────
pipeline = load_pipeline()

st.sidebar.header("🕹️ Single Drive Analysis")
st.sidebar.info("Enter SMART attributes manually to assess a single drive.")

# Dynamic inputs based on top features if available, otherwise defaults
if pipeline:
    features = pipeline.selector.top_features
else:
    features = ["smart_1_raw", "smart_5_raw", "smart_7_raw", "smart_187_raw", "smart_197_raw"]

manual_input = {}
for feat in features[:10]: # Limit to top 10 for UI clarity
    manual_input[feat] = st.sidebar.number_input(f"{feat}", value=0.0)

if st.sidebar.button("Predict Single Drive"):
    if pipeline:
        # Create a 1-row dataframe
        input_df = pd.DataFrame([manual_input])
        # Ensure all required features are present
        for f in features:
            if f not in input_df.columns:
                input_df[f] = 0.0
        input_df = input_df[features]
        
        prob = pipeline.trainer.predict_proba(input_df)[0]
        
        st.sidebar.divider()
        st.sidebar.subheader("Result")
        if prob > 0.6:
            st.sidebar.error(f"CRITICAL: {prob*100:.1f}% Risk")
        elif prob > 0.4:
            st.sidebar.warning(f"CAUTION: {prob*100:.1f}% Risk")
        else:
            st.sidebar.success(f"HEALTHY: {prob*100:.1f}% Risk")
            
        st.plotly_chart(create_gauge(prob), use_container_width=True)
    else:
        st.sidebar.error("Model not found in models/ directory.")

# ──────────────────────────────────────────────────────────────────────────────
# Main Section: Batch Prediction
# ──────────────────────────────────────────────────────────────────────────────
st.header("📊 Batch Fleet Analysis")
uploaded_file = st.file_uploader("Upload CSV fleet data for analysis", type=["csv"])

if uploaded_file is not None:
    try:
        raw_df = pl.read_csv(uploaded_file)
        
        if pipeline:
            with st.spinner("Analyzing fleet health..."):
                results = pipeline.score(raw_df)
            
            # Metrics
            total_drives = results['serial_number'].nunique()
            alerts = results['alert'].sum()
            avg_risk = results['failure_prob'].mean()
            
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Drives Processed", total_drives)
            m2.metric("Critical Alerts Found", int(alerts), delta=f"{alerts/total_drives*100:.1f}%", delta_color="inverse")
            m3.metric("Average Fleet Risk", f"{avg_risk*100:.1f}%")
            
            # Visuals
            v1, v2 = st.columns([2, 1])
            
            with v1:
                st.subheader("At-Risk Drive List")
                # Highlight critical in red
                def highlight_risk(s):
                    return ['background-color: #ffcccc' if v > 0.6 else '' for v in s]
                
                display_df = results.sort_values("failure_prob", ascending=False).head(50)
                st.dataframe(display_df.style.apply(highlight_risk, subset=['failure_prob']), use_container_width=True)
                
            with v2:
                st.subheader("Health Distribution")
                health_counts = pd.Series([
                    "Healthy" if p < 0.4 else "Warning" if p < 0.7 else "Critical" 
                    for p in results['failure_prob']
                ]).value_counts()
                
                fig_pie = px.pie(
                    values=health_counts.values, 
                    names=health_counts.index,
                    color=health_counts.index,
                    color_discrete_map={'Healthy':'#28a745', 'Warning':'#ffc107', 'Critical':'#dc3545'}
                )
                st.plotly_chart(fig_pie, use_container_width=True)
            
            # Download
            csv = results.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Full Prediction Report",
                data=csv,
                file_name=f"YTA_Prediction_Report_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime='text/csv',
            )
            
        else:
            st.error("Inference Pipeline artifact missing. Please run the training pipeline first.")
            
    except Exception as e:
        st.error(f"Error processing file: {e}")

# ──────────────────────────────────────────────────────────────────────────────
# Branding & Help
# ──────────────────────────────────────────────────────────────────────────────
st.divider()
with st.expander("📖 How it Works"):
    st.write("""
    This system uses a **Sophisticated Deep Neural Network** to predict drive failures 14 days in advance.
    - **Step 1**: Raw SMART data is uploaded or entered.
    - **Step 2**: The AI cleans and normalizes the data, handling missing values automatically.
    - **Step 3**: A 3-layer TensorFlow model assesses patterns associated with failing drives.
    - **Step 4**: High-risk drives are flagged with an 'Alert' for immediate maintenance.
    """)

st.markdown("<br><center><p style='color: grey;'>© 2026 YTA Initiative | Advanced Predictive Maintenance Division</p></center>", unsafe_allow_html=True)
