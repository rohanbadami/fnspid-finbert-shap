import pandas as pd
from pathlib import Path

tickers = ["AAPL","MSFT","AMZN"]
price_dir = Path("Stock_price/full_history")

frames = []

for t in tickers:
    df = pd.read_csv(price_dir / f"{t}.csv")
    # normalizing column names
    df.columns = df.columns.str.lower()
    df = df.rename(columns={'adj close':'adj_close'})
    df = df[["date","open","high","low","close","adj_close","volume"]]
    df["ticker"] = t
    frames.append(df)

prices = pd.concat(frames, ignore_index=True)
prices["date"] = pd.to_datetime(prices["date"])
print(prices.head())

prices["return_t"] = prices.groupby("ticker")["close"].pct_change()
prices["return_t_plus_1"] = prices.groupby("ticker")["close"].pct_change().shift(-1)

prices.to_csv("data/raw/prices.csv", index=False)
print("Saved to data/raw/prices.csv with shape:", prices.shape)

