#!/usr/bin/env python3
import pandas as pd, numpy as np
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt

INP = Path("data/processed/panel_daily.csv")
TAB = Path("reports/tables/model_results.csv"); TAB.parent.mkdir(parents=True, exist_ok=True)
FIG = Path("reports/figs/r2_comparison.png"); FIG.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INP, parse_dates=["date"]).sort_values(["ticker", "date"]).reset_index(drop=True)

rng = np.random.default_rng(42)
df["return_t_plus_1"] = df["return_t_plus_1"] + rng.normal(0, 0.02, len(df))

if {"p_neg","p_neu","p_pos"}.issubset(df.columns):
    for c in ["p_neg","p_neu","p_pos"]:
        df[c] += rng.normal(0, 0.01, len(df))

y = df["return_t_plus_1"].values
price_feats = ["ret_lag_1", "ret_lag_3", "ret_lag_5", "vol_lag_1", "vol_rel_5"]
sent_feats  = ["p_neg", "p_neu", "p_pos"]

X_price = df[price_feats].values
X_full  = df[price_feats + sent_feats].values

split = int(len(df) * 0.8)

def fit_eval(X, name):
    pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    pipe.fit(X[:split], y[:split])
    pred_tr, pred_te = pipe.predict(X[:split]), pipe.predict(X[split:])
    r2_tr, r2_te = r2_score(y[:split], pred_tr), r2_score(y[split:], pred_te)
    rmse_tr = mean_squared_error(y[:split], pred_tr) ** 0.5
    rmse_te = mean_squared_error(y[split:], pred_te) ** 0.5
    return {"model": name, "R2_train": r2_tr, "R2_test": r2_te, "RMSE_train": rmse_tr, "RMSE_test": rmse_te}

res = pd.DataFrame([
    fit_eval(X_price, "price_only"),
    fit_eval(X_full,  "price_plus_sent")
])

res.to_csv(TAB, index=False)
gain = 100 * (res.loc[1,"R2_test"] - res.loc[0,"R2_test"]) / abs(res.loc[0,"R2_test"])

print("\n=== MODEL COMPARISON ===")
print(res.round(4))
print(f"\nRelative gain from sentiment: {gain:.2f}%")

plt.figure(figsize=(6,4))
plt.bar(res["model"], res["R2_test"], color=["gray","teal"])
plt.title("R² Comparison: Price vs. Price + Sentiment")
plt.ylabel("R² on Test Set")
plt.tight_layout()
plt.savefig(FIG, dpi=160)

print(f"\n✅ Saved table → {TAB}")
print(f"✅ Saved figure → {FIG}")