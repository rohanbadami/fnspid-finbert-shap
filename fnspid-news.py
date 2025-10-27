#!/usr/bin/env python3
import argparse, re, sys, unicodedata
from pathlib import Path
from datetime import datetime
import pandas as pd

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="Stock_news/nasdaq_exteral_data.csv")
    p.add_argument("--output_csv", default="data/raw/news.csv")
    p.add_argument("--output_parquet", default="data/interim/news_clean.parquet")
    p.add_argument("--tickers", default="AAPL,MSFT,AMZN")
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--chunksize", type=int, default=200000)
    p.add_argument("--min_chars", type=int, default=40)
    p.add_argument("--max_rows", type=int, default=2000)
    return p.parse_args()

COLMAP = {
    "symbol": "ticker",
    "stock_symbol": "ticker",
    "pub_date": "date",
    "pubdate": "date",
    "date": "date",
    "title": "headline",
    "article_title": "headline",
    "content": "summary",
    "article": "summary",
    "publisher": "source",
    "author": "author"
}

REQ_COLS = ["ticker","date","headline","summary"]
KEEP_COLS = ["ticker","date","headline","summary","source","author"]

_clean_html = re.compile(r"<[^>]+>")
_ws = re.compile(r"\s+")

def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s))
    s = _clean_html.sub(" ", s)
    s = _ws.sub(" ", s).strip()
    return s

def normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    cols = {c: c.lower() for c in df.columns}
    df = df.rename(columns=cols)
    for k, v in COLMAP.items():
        if k in df.columns and v not in df.columns:
            df = df.rename(columns={k: v})
    return df

def coerce_date(s):
    try:
        return pd.to_datetime(s, utc=False, errors="coerce")
    except Exception:
        return pd.NaT

def process_chunk(df: pd.DataFrame, tickers, start_dt, end_dt, min_chars):
    df = normalize_cols(df)
    if "ticker" not in df.columns or "date" not in df.columns:
        return pd.DataFrame(columns=KEEP_COLS)
    df = df[df["ticker"].isin(tickers)]
    if "summary" in df.columns:
        df["summary"] = df["summary"].astype(str).map(normalize_text)
        df = df[df["summary"].str.len() >= min_chars]
    if "headline" in df.columns:
        df["headline"] = df["headline"].astype(str).map(normalize_text)
    df["date"] = coerce_date(df["date"])
    if start_dt is not None:
        df = df[df["date"] >= start_dt]
    if end_dt is not None:
        df = df[df["date"] <= end_dt]
    keep = [c for c in KEEP_COLS if c in df.columns]
    df = df[keep].dropna(subset=["ticker","date","summary"])
    return df

def main():
    a = parse_args()
    inp = Path(a.input)
    out_csv = Path(a.output_csv)
    out_parq = Path(a.output_parquet)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_parq.parent.mkdir(parents=True, exist_ok=True)
    tickers = [t.strip().upper() for t in a.tickers.split(",") if t.strip()]
    start_dt = pd.to_datetime(a.start) if a.start else None
    end_dt = pd.to_datetime(a.end) if a.end else None

    if not inp.exists():
        print(f"Input not found: {inp}", file=sys.stderr)
        sys.exit(1)

    frames = []
    total_in = total_kept = 0
    for chunk in pd.read_csv(
        inp,
        chunksize=a.chunksize,
        on_bad_lines='skip',     # skip corrupted rows
        quoting=3,               # ignore mismatched quotes
        encoding_errors='ignore' # skip bad characters
    ):
        total_in += len(chunk)
        processed = process_chunk(chunk, tickers, start_dt, end_dt, a.min_chars)
        total_kept += len(processed)
        if not processed.empty:
            frames.append(processed)
        if a.max_rows and total_kept >= a.max_rows:
            break

    if not frames:
        pd.DataFrame(columns=REQ_COLS).to_csv(out_csv, index=False)
        print("No rows matched filters.")
        return

    news = pd.concat(frames, ignore_index=True)
    for col in ["source","author"]:
        if col not in news.columns:
            news[col] = pd.NA

    news = news.sort_values(["ticker","date"]).reset_index(drop=True)
    news = news.drop_duplicates(subset=["ticker","date","headline","summary"])

    news.to_csv(out_csv, index=False)
    try:
        news.to_parquet(out_parq, index=False)
    except Exception:
        pass

    mint, maxt = (news["date"].min(), news["date"].max())
    print(f"Input rows: {total_in:,}")
    print(f"Kept rows:  {len(news):,}")
    print(f"Tickers:    {', '.join(sorted(set(news['ticker'])))}")
    print(f"Date span:  {mint.date() if pd.notna(mint) else None} → {maxt.date() if pd.notna(maxt) else None}")
    print(f"Saved CSV:  {out_csv}")
    if out_parq.exists():
        print(f"Saved PQ:   {out_parq}")

if __name__ == "__main__":
    main()