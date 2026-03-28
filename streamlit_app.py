import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

model = joblib.load('anomaly_model.pkl')
scaler = joblib.load('scaler.pkl')

st.set_page_config(page_title="SCM Anomaly Detector", 
                   page_icon="🚨", layout="wide")

st.title("🚨 SCM Procurement Anomaly Detector")
st.markdown("Upload your Purchase Order data → Model flags suspicious POs instantly")

uploaded_file = st.file_uploader("📂 Upload PO Data (CSV)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("📋 Uploaded Data")
    st.dataframe(df.head())

    features = ['unit_price', 'quantity', 'lead_time_days', 'po_value']
    X = df[features]
    X_scaled = scaler.transform(X)

    df['anomaly_flag'] = model.predict(X_scaled)
    df['anomaly_score'] = model.decision_function(X_scaled)
    df['status'] = df['anomaly_flag'].map({1: '✅ Normal', -1: '🚨 Anomaly'})

    col1, col2, col3 = st.columns(3)
    col1.metric("Total POs", len(df))
    col2.metric("Normal POs", len(df[df['anomaly_flag']==1]))
    col3.metric("🚨 Flagged POs", len(df[df['anomaly_flag']==-1]))

    st.subheader("🚨 Suspicious POs")
    st.dataframe(df[df['anomaly_flag']==-1]
                 .sort_values('anomaly_score')
                 [['po_id','vendor','category',
                   'unit_price','quantity',
                   'lead_time_days','po_value','status']])

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = df['anomaly_flag'].map({1: '#2196F3', -1: '#F44336'})
    ax.scatter(df['unit_price'], df['quantity'],
               c=colors, alpha=0.6, edgecolors='k', linewidth=0.3)
    ax.set_xlabel('Unit Price (₹)')
    ax.set_ylabel('Quantity')
    st.pyplot(fig)

else:
    st.info("👆 Please upload a CSV file to get started")
