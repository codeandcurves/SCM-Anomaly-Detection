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