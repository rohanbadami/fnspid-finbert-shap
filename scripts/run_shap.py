#!/usr/bin/env python3
import pandas as pd, shap, numpy as np
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt

# Paths
INP = Path("data/processed/panel_daily.csv")
OUT_FIG = Path("reports/figs/shap_summary.png"); OUT_FIG.parent.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(INP).sort_values(["ticker","date"]).reset_index(drop=True)
y = df["return_t_plus_1"].values
price_feats = ["ret_lag_1","ret_lag_3","ret_lag_5","vol_lag_1","vol_rel_5"]
sent_feats  = ["p_neg","p_neu","p_pos"]
features = price_feats + sent_feats

X = df[features].values
split = int(len(df)*0.8)

# Model pipeline
pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
pipe.fit(X[:split], y[:split])

# SHAP explainability
explainer = shap.Explainer(pipe["ridge"], X[:split])
shap_values = explainer(X[:split])

plt.figure(figsize=(8,5))
shap.summary_plot(
    shap_values,
    features=X[:split],
    feature_names=features,
    show=False,
    plot_type="bar"
)
plt.title("Top Features Driving Predicted Next-Day Returns")
plt.tight_layout()
plt.savefig(OUT_FIG, dpi=200)
print(f"Saved SHAP summary {OUT_FIG}")