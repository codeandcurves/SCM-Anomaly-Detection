# SCM Procurement Anomaly Detection

##  Business Use Case
Flags suspicious Purchase Orders — price spikes, quantity 
outliers, and unrealistic lead times in SCM procurement data.

## Tech Stack
Python | Scikit-learn | Pandas | Streamlit | Joblib

## Model
- Algorithm  : Isolation Forest
- Features   : unit_price, quantity, lead_time_days, po_value
- Result     : Flagged 19 suspicious POs out of 320 (6%)

## How to Run
1. pip install -r requirements.txt
2. python anomaly_detection.py
3. streamlit run streamlit_app.py

## Author
Vinoth Kumar | Senior SCM Executive → Data Analyst
LinkedIn: linkedin.com/in/vinoth-kumar-b0602057
GitHub  : github.com/codeandcurves
