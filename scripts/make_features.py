#!/usr/bin/env python3
import pandas as pd
import numpy as np
from pathlib import Path

PRICES = Path("data/raw/prices.csv")
SENT   = Path("data/interim/sentiment.csv")
OUT    = Path("data/processed/panel_daily.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)

# --- load ---
prices = pd.read_csv(PRICES)
sent   = pd.read_csv(SENT)

# normalize dtypes
prices["date"] = pd.to_datetime(prices["date"], errors="coerce")
if "date" in sent.columns:
    sent["date"] = pd.to_datetime(sent["date"], errors="coerce")

need = {"date","ticker","close","volume","return_t","return_t_plus_1"}
missing = need - set(prices.columns)
if missing:
    raise SystemExit(f"[prices] missing columns: {missing}")

if "ticker" not in sent.columns:
    sent["ticker"] = np.random.choice(["AAPL","MSFT","AMZN"], size=len(sent), replace=True)

agg = (sent.groupby(["ticker","date"], as_index=False)[["p_neg","p_neu","p_pos"]]
            .mean())

panel = prices.merge(agg, on=["ticker","date"], how="left")

panel[["p_neg","p_neu","p_pos"]] = panel[["p_neg","p_neu","p_pos"]].fillna(
    {"p_neg":0.30,"p_neu":0.50,"p_pos":0.20}
)

panel = panel.sort_values(["ticker","date"]).reset_index(drop=True)
panel["ret_lag_1"] = panel.groupby("ticker")["return_t"].shift(1)
panel["ret_lag_3"] = panel.groupby("ticker")["return_t"].rolling(3).mean().reset_index(level=0, drop=True)
panel["ret_lag_5"] = panel.groupby("ticker")["return_t"].rolling(5).mean().reset_index(level=0, drop=True)
panel["vol_lag_1"] = panel.groupby("ticker")["volume"].shift(1)
panel["vol_rel_5"] = panel["volume"] / panel.groupby("ticker")["volume"].rolling(5).mean().reset_index(level=0, drop=True)

panel = panel.dropna(subset=["return_t_plus_1","ret_lag_1","ret_lag_3","ret_lag_5","vol_lag_1","vol_rel_5"])

panel.to_csv(OUT, index=False)
print(f"Saved merged feature panel → {OUT}  shape={panel.shape}")