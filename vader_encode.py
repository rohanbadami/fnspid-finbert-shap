import pandas as pd
from pathlib import Path
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk

nltk.download('vader_lexicon', quiet=True)

INP = Path("data/raw/news.csv")
OUT = Path("data/interim/sentiment.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INP)
# normalize expected columns
rename_map = {"text":"summary","article":"summary","Article":"summary",
              "headline":"headline","Article_title":"headline",
              "date":"date","Date":"date"}
for k,v in rename_map.items():
    if k in df.columns and v not in df.columns:
        df = df.rename(columns={k:v})

if "summary" not in df.columns:
    raise SystemExit("No 'summary' column found in data/raw/news.csv")

# sentiment
an = SentimentIntensityAnalyzer()
scores = df["summary"].astype(str).apply(an.polarity_scores)
scored = pd.DataFrame(list(scores)).rename(columns={"neg":"p_neg","neu":"p_neu","pos":"p_pos"})

# attach + tidy
out = pd.concat([df.reset_index(drop=True), scored[["p_neg","p_neu","p_pos"]]], axis=1)
# best effort parse date; keep original if parsing fails
if "date" in out.columns:
    out["date"] = pd.to_datetime(out["date"], errors="coerce")

out.to_csv(OUT, index=False)
print(f"Saved VADER sentiment → {OUT}  shape={out.shape}")