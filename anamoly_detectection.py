# =============================================================
# ANOMALY DETECTION IN SCM PROCUREMENT DATA
# Model: Isolation Forest | Author: Vinoth Kumar
# Use Case: Flag suspicious POs — price spikes, qty outliers
# =============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
print("✅ Libraries loaded successfully")

# STEP 2 — GENERATE SYNTHETIC SCM PROCUREMENT DATA
#normal Procurement data
n_normal=300

# =============================================================
# STEP 2 — GENERATE SYNTHETIC SCM PROCUREMENT DATA
# =============================================================

# Normal procurement data
n_normal = 300

data = pd.DataFrame({
    'po_id'         : [f'PO-{i:04d}' for i in range(1, n_normal + 1)],
    'vendor'        : np.random.choice(['Vendor_A','Vendor_B','Vendor_C','Vendor_D'], n_normal),
    'category'      : np.random.choice(['Cable','Transformer','Inverter','Structure','Panel'], n_normal),
    'unit_price'    : np.random.normal(loc=5000, scale=500, size=n_normal),    # avg ₹5000
    'quantity'      : np.random.normal(loc=50, scale=10, size=n_normal),       # avg 50 units
    'lead_time_days': np.random.normal(loc=30, scale=5, size=n_normal),        # avg 30 days
    'po_value'      : None  # calculated below
})

# Inject 20 anomalies — real-world suspicious POs
anomalies = pd.DataFrame({
    'po_id'         : [f'PO-ANOM-{i:03d}' for i in range(1, 21)],
    'vendor'        : np.random.choice(['Vendor_A','Vendor_B','Vendor_C','Vendor_D'], 20),
    'category'      : np.random.choice(['Cable','Transformer','Inverter','Structure','Panel'], 20),
    'unit_price'    : np.random.choice([500, 18000, 25000], 20),   # too low or too high
    'quantity'      : np.random.choice([5, 500, 800], 20),         # suspiciously low/high
    'lead_time_days': np.random.choice([2, 90, 120], 20),          # unrealistic lead times
    'po_value'      : None
})

# Combine & calculate PO value
df = pd.concat([data, anomalies], ignore_index=True)
df['po_value'] = df['unit_price'] * df['quantity']
df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

print(f"✅ Dataset created: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"   Normal POs  : {n_normal}")
print(f"   Anomaly POs : 20")
print(f"\n{df[['po_id','unit_price','quantity','lead_time_days','po_value']].head(5)}")

#STEP 3 — FEATURE ENGINEERING

features=['unit_price','quantity','lead_time_days','po_value']

X=df[features].copy()

scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)

df[features].describe()

# EDA before modeling

print(f"\n NUll Values:\n{df.isnull().sum()}")

#Outliers check

print("\n IQR-based Outlier Count (pre-model):")

for col in features:
    Q1=df[col].quantile(0.25)
    Q3=df[col].quantile(0.75)
    IQR=Q3-Q1
    outliers=df[(df[col]<Q1-1.5*IQR)| df[col]>Q1+1.5*IQR]
    print(f" {col:<20}:{len(outliers)} outliers")

    #Avg Po Value by Vendor
    print(df.groupby('vendor')['po_value'].mean().round(2))

    #Category wise avg unit price
    print(df.groupby('category')['unit_price'].mean().round(2))

    print(df[features].corr().round(2))
    print(df[features].skew().round(2))

#Training the model

model=IsolationForest(
    n_estimators=100,
    contamination=0.06, 
    max_samples='auto',
    random_state=42
)

model.fit(X_scaled)

#Flagging & Labelling

df['anomaly_flag']=model.predict(X_scaled)
df['anomaly_score']=model.decision_function(X_scaled)

df['status']=df['anomaly_flag'].map({1:'Normal',-1 : 'Anamaly'})

anomalies_found=df[df['anomaly_flag']==-1]
normal_pos=df[df['anomaly_flag']==1]

print("Anomalies found:", len(anomalies_found))
print("Normal points:", len(normal_pos))

print(anomalies_found[['po_id','vendor','category',
      'unit_price','quantity',
      'lead_time_days','anomaly_score']]
      .sort_values('anomaly_score')
      .head(5))

#Visualize


fig = plt.figure(figsize=(14, 6))
gs = gridspec.GridSpec(1, 2)

#Chart 1: Unit Price vs Quantity (scatter)
ax1 = fig.add_subplot(gs[0])
colors = df['anomaly_flag'].map({1: '#2196F3', -1: '#F44336'})
ax1.scatter(df['unit_price'], df['quantity'],
            c=colors, alpha=0.6, edgecolors='k', linewidth=0.3)
ax1.set_title('🔍 Anomaly Detection — Unit Price vs Quantity', fontsize=11)
ax1.set_xlabel('Unit Price (₹)')
ax1.set_ylabel('Quantity')
ax1.legend(handles=[
    plt.Line2D([0],[0], marker='o', color='w',
               markerfacecolor='#2196F3', label='Normal'),
    plt.Line2D([0],[0], marker='o', color='w',
               markerfacecolor='#F44336', label='Anomaly')
], loc='upper right')

# Chart 2: Anomaly Score Distribution
ax2 = fig.add_subplot(gs[1])
ax2.hist(df[df['anomaly_flag']==1]['anomaly_score'],
         bins=30, color='#2196F3', alpha=0.7, label='Normal')
ax2.hist(df[df['anomaly_flag']==-1]['anomaly_score'],
         bins=10, color='#F44336', alpha=0.7, label='Anomaly')
ax2.set_title('📊 Anomaly Score Distribution', fontsize=11)
ax2.set_xlabel('Anomaly Score (lower = more suspicious)')
ax2.set_ylabel('Count')
ax2.legend()

plt.tight_layout()
plt.savefig('anomaly_detection_chart.png', dpi=150)
plt.show()
print("Charts saved as anomaly_detection_chart.png")



# =============================================================
# STEP 7 — BUSINESS SUMMARY REPORT
# =============================================================

total_po_value = df['po_value'].sum()
anomaly_po_value = anomalies_found['po_value'].sum()
risk_percentage = (anomaly_po_value / total_po_value) * 100

print("=" * 55)
print("         🏢 SCM ANOMALY DETECTION REPORT")
print("=" * 55)
print(f"\n📦 Total POs Analysed     : {len(df)}")
print(f"✅ Normal POs             : {len(normal_pos)}")
print(f"🚨 Suspicious POs Flagged : {len(anomalies_found)}")
print(f"\n💰 Total PO Value         : ₹{total_po_value:,.0f}")
print(f"⚠️  At-Risk PO Value       : ₹{anomaly_po_value:,.0f}")
print(f"📊 Risk Exposure          : {risk_percentage:.1f}%")

print(f"\n🔍 Top 3 Riskiest POs:")
top3 = anomalies_found[['po_id','vendor','category',
        'unit_price','quantity','po_value','anomaly_score']]\
        .sort_values('anomaly_score').head(3)
print(top3.to_string(index=False))

print(f"\n🏭 Anomalies by Vendor:")
print(anomalies_found['vendor'].value_counts())

print(f"\n📦 Anomalies by Category:")
print(anomalies_found['category'].value_counts())

print("\n" + "=" * 55)
print("✅ Report Complete — Model Ready for Deployment")
print("=" * 55)

import joblib

# Save model & scaler together
joblib.dump(model, 'anomaly_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("Model saved as anomaly_model.pkl")
print("Scaler saved as scaler.pkl")
print("\nFiles ready for deployment:")
print("   anomaly_detection.py  → training script")
print("   anomaly_model.pkl     → trained model")
print("   scaler.pkl            → fitted scaler")

# =============================================================
# STREAMLIT APP — SCM ANOMALY DETECTION
# Author: Vinoth Kumar
# =============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# Load saved model & scaler
model = joblib.load('anomaly_model.pkl')
scaler = joblib.load('scaler.pkl')

# Page config
st.set_page_config(page_title="SCM Anomaly Detector", 
                   page_icon="🚨", layout="wide")

st.title("🚨 SCM Procurement Anomaly Detector")
st.markdown("Upload your Purchase Order data → Model flags suspicious POs instantly")

# File uploader
uploaded_file = st.file_uploader("📂 Upload PO Data (CSV)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("📋 Uploaded Data")
    st.dataframe(df.head())

    # Scale & predict
    features = ['unit_price', 'quantity', 'lead_time_days', 'po_value']
    X = df[features]
    X_scaled = scaler.transform(X)

    df['anomaly_flag'] = model.predict(X_scaled)
    df['anomaly_score'] = model.decision_function(X_scaled)
    df['status'] = df['anomaly_flag'].map({1: '✅ Normal', -1: '🚨 Anomaly'})

    # Metrics row
    col1, col2, col3 = st.columns(3)
    col1.metric("Total POs", len(df))
    col2.metric("Normal POs", len(df[df['anomaly_flag']==1]))
    col3.metric("🚨 Flagged POs", len(df[df['anomaly_flag']==-1]))

    # Anomaly table
    st.subheader("🚨 Suspicious POs")
    st.dataframe(df[df['anomaly_flag']==-1]
                 .sort_values('anomaly_score')
                 [['po_id','vendor','category',
                   'unit_price','quantity',
                   'lead_time_days','po_value','status']])

    # Chart
    st.subheader("📊 Unit Price vs Quantity")
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = df['anomaly_flag'].map({1: '#2196F3', -1: '#F44336'})
    ax.scatter(df['unit_price'], df['quantity'],
               c=colors, alpha=0.6, edgecolors='k', linewidth=0.3)
    ax.set_xlabel('Unit Price (₹)')
    ax.set_ylabel('Quantity')
    st.pyplot(fig)

else:
    st.info("👆 Please upload a CSV file to get started")

# Export test data for Streamlit
df.to_csv('test_po_data.csv', index=False)
print("✅ test_po_data.csv saved!")

