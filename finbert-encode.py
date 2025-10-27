#!/usr/bin/env python3
import argparse, json, math, re, time, unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import softmax
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from tqdm import tqdm

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/raw/news.csv")
    p.add_argument("--output_csv", default="data/interim/sentiment.csv")
    p.add_argument("--output_parquet", default="data/interim/sentiment.parquet")
    p.add_argument("--meta_json", default="data/interim/sentiment_meta.json")
    p.add_argument("--model", default="ProsusAI/finbert")
    p.add_argument("--text_cols", default="summary,headline,text")
    p.add_argument("--concat_mode", choices=["first_nonempty","headline_plus_summary"], default="first_nonempty")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--sample_n", type=int, default=0)  # 0 = all
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--drop_duplicates", action="store_true")
    p.add_argument("--min_chars", type=int, default=20)
    return p.parse_args()

_html = re.compile(r"<[^>]+>")
_ws = re.compile(r"\s+")

def clean_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s))
    s = _html.sub(" ", s)
    s = _ws.sub(" ", s).strip()
    return s

def pick_device():
    if torch.cuda.is_available(): return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")

def build_text_column(df: pd.DataFrame, cols: list[str], mode: str, min_chars: int) -> pd.Series:
    cols = [c for c in [c.strip() for c in cols] if c in df.columns]
    if not cols:  # last resort: use any string-ish column
        cols = [c for c in df.columns if df[c].dtype == "object"]
    if mode == "headline_plus_summary" and {"headline", "summary"}.issubset(set(df.columns)):
        txt = (df["headline"].fillna("") + ". " + df["summary"].fillna("")).map(clean_text)
    else:
        txt = pd.Series("", index=df.index)
        for c in cols:
            txt = txt.mask(txt.str.len() == 0, df[c].fillna("").map(clean_text))
    txt = txt.where(txt.str.len() >= min_chars, "")
    return txt

def batched(iterable, n):
    total = len(iterable)
    for i in range(0, total, n):
        yield iterable[i : i + n]

def main():
    a = parse_args()
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)

    inp = Path(a.input)
    out_csv = Path(a.output_csv); out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_parq = Path(a.output_parquet); out_parq.parent.mkdir(parents=True, exist_ok=True)
    meta_path = Path(a.meta_json); meta_path.parent.mkdir(parents=True, exist_ok=True)

    if not inp.exists():
        raise FileNotFoundError(f"Input not found: {inp}")

    df = pd.read_csv(inp)
    if df.empty:
        raise ValueError(f"Input has 0 rows: {inp}")

    # Normalize common column names
    rename_map = {"Stock_symbol":"ticker","stock_symbol":"ticker","Symbol":"ticker",
                  "Date":"date","pub_date":"date","Article_title":"headline","title":"headline",
                  "Article":"summary","content":"summary","text":"summary"}
    for k, v in rename_map.items():
        if k in df.columns and v not in df.columns: df = df.rename(columns={k: v})

    # Keep useful passthrough cols if present
    passthrough = [c for c in ["ticker","date","headline","summary","source","author","url"] if c in df.columns]

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    if a.drop_duplicates:
        df = df.drop_duplicates(subset=[c for c in ["ticker","date","headline","summary"] if c in df.columns])

    text_cols = [c.strip() for c in a.text_cols.split(",") if c.strip()]
    df["__text__"] = build_text_column(df, text_cols, a.concat_mode, a.min_chars)
    df = df[df["__text__"].str.len() >= a.min_chars].reset_index(drop=True)

    if a.sample_n and a.sample_n < len(df):
        df = df.sample(a.sample_n, random_state=a.seed).reset_index(drop=True)

    device = pick_device()
    model_name = a.model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
    model.eval()

    texts = df["__text__"].tolist()
    probs = np.zeros((len(texts), 3), dtype=np.float32)

    start = time.time()
    for idxs in tqdm(list(batched(list(range(len(texts))), a.batch_size)), desc="FinBERT encoding"):
        batch_texts = [texts[i] for i in idxs]
        enc = tokenizer(batch_texts, padding=True, truncation=True, max_length=a.max_length, return_tensors="pt")
        for k in enc: enc[k] = enc[k].to(device)
        with torch.no_grad():
            logits = model(**enc).logits
            p = softmax(logits, dim=-1).detach().cpu().numpy()
            probs[idxs, :] = p

    probs_df = pd.DataFrame(probs, columns=["p_neg","p_neu","p_pos"])
    out = pd.concat([df[passthrough + ["__text__"]].reset_index(drop=True), probs_df], axis=1)
    out = out.rename(columns={"__text__":"text_used"})
    out.to_csv(out_csv, index=False)
    try:
        out.to_parquet(out_parq, index=False)
    except Exception:
        pass

    meta = {
        "input_path": str(inp),
        "rows_input": int(len(texts)),
        "rows_output": int(len(out)),
        "model": model_name,
        "device": str(device),
        "batch_size": a.batch_size,
        "max_length": a.max_length,
        "concat_mode": a.concat_mode,
        "text_cols_tried": text_cols,
        "min_chars": a.min_chars,
        "sample_n": a.sample_n,
        "runtime_sec": round(time.time() - start, 2),
        "outputs": {"csv": str(out_csv), "parquet": str(out_parq)}
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"✅ Saved: {out_csv}  | shape={out.shape}")
    if out_parq.exists(): print(f"✅ Saved: {out_parq}")
    print(f"🧾 Meta: {meta_path}")

if __name__ == "__main__":
    main()