"""
prepare_dataset.py
------------------
Stage 1: Baseline dataset from SEntFiN.csv.

BASELINE = RAW. Text is cleaned (whitespace, encoding) but NOT enriched.
No aspect taxonomy, no entity injection, no contrastive pairs.
Each (headline, entity, sentiment) triple becomes one row.
The `text` column is the raw headline. The `aux` column is the entity name.

Output : data/baseline_dataset.csv
Log    : logs/baseline_dataset_prep_log.json

Usage:
    python prepare_dataset.py
"""

import pandas as pd
import ast, os, re, json
from datetime import datetime
from config import CONFIG

LABEL_MAP   = {"negative": 0, "neutral": 1, "positive": 2}
LABEL_NAMES = {0: "negative", 1: "neutral", 2: "positive"}


def clean_text(text: str) -> str:
    """Minimal cleaning — whitespace normalisation and ASCII-safe only."""
    text = str(text).strip()
    text = re.sub(r"\s+",           " ",     text)
    text = re.sub(r"[^\x20-\x7E]", " ",     text)
    text = re.sub(r"https?://\S+",  "[URL]", text)
    text = re.sub(r"([!?.]){3,}",   r"\1\1", text)
    return text.strip()


# Robust financial stopwords to filter out from entity extraction
FINANCIAL_STOPWORDS = {
    "market", "stock", "price", "shares", "profit", "loss", "revenue", "earnings",
    "q1", "q2", "q3", "q4", "fiscal", "quarter", "annual", "dividend", "yield",
    "nasdaq", "nyse", "index", "nifty", "sensex", "ceo", "cfo", "analyst",
    "brokerage", "rating", "target", "guidance", "outlook", "deal", "merger",
    "growth", "decline", "surge", "slump", "rally", "drop", "fell", "rose",
    "company", "firm", "industry", "sector", "economy", "volatility", "investor",
    "trading", "exchange", "listing", "ipo", "bank", "government", "policy"
}

def extract_entities(text: str) -> str:
    """Extracts the most prominent entity (Ticker or Capitalised Name)."""
    # 1. Look for tickers ($AAPL, $TSLA)
    tickers = re.findall(r"\$([A-Za-z]+)", text)
    if tickers:
        return tickers[0].upper()
    
    # 2. Look for capitalised multi-word or single-word entities
    # Exclude words at the start of the sentence unless consistently capitalised
    words = text.split()
    candidates = []
    for i, word in enumerate(words):
        clean_word = re.sub(r"[^\w]", "", word)
        if not clean_word: continue
        
        # If it's capitalised and not a stopword
        if clean_word[0].isupper() and clean_word.lower() not in FINANCIAL_STOPWORDS:
            # If it's the first word, check if it's very long or look at next word
            if i == 0:
                if len(clean_word) > 3: candidates.append(clean_word)
            else:
                candidates.append(clean_word)
                
    if candidates:
        return candidates[0]
        
    return "Market"

def prepare():
    OUTPUT_CSV = CONFIG["baseline_csv"]
    LOG_PATH   = os.path.join(CONFIG["log_dir"], "baseline_dataset_prep_log.json")

    print("\n" + "=" * 65)
    print("  STAGE 1: BASELINE DATASET  (FiQA TASK 1 ADAPTATION)")
    print("=" * 65)
    print(f"  Input  : {CONFIG['raw_data']}")
    print(f"  Output : {OUTPUT_CSV}")

    if not os.path.exists(CONFIG["raw_data"]):
        raise FileNotFoundError(CONFIG["raw_data"])

    df_raw = pd.read_csv(CONFIG["raw_data"])
    rows   = []
    stats  = {
        "raw_rows": len(df_raw), "parse_errors": 0,
        "empty_text": 0, "unknown_label": 0,
        "dedup_removed": 0, "final_rows": 0
    }

    # FiQA Task 1 schema: Sentence,Sentiment
    for _, row in df_raw.iterrows():
        sentence = str(row.get("Sentence", "")).strip()
        sentiment = str(row.get("Sentiment", "")).strip().lower()

        if not sentence or len(sentence) < 4:
            stats["empty_text"] += 1
            continue

        if sentiment not in LABEL_MAP:
            stats["unknown_label"] += 1
            continue

        entity = extract_entities(sentence)
        title  = clean_text(sentence)

        rows.append({
            "text":   title,
            "aux":    entity,
            "label":  LABEL_MAP[sentiment],
            "group":  title,
            "source": "FiQATask",
        })

    df = pd.DataFrame(rows)

    # Dedup + conflict removal
    before = len(df)
    df = df.drop_duplicates(subset=["text", "aux", "label"])
    conflict_mask = df.duplicated(subset=["text", "aux"], keep=False)
    n_conflict    = int(conflict_mask.sum())
    if n_conflict:
        stats["conflict_skipped"] = n_conflict
        df = df[~conflict_mask]
    stats["dedup_removed"] = before - len(df)
    stats["final_rows"]    = len(df)

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    vc = df["label"].value_counts().sort_index().to_dict()
    stats["label_distribution"] = {LABEL_NAMES[k]: int(v) for k, v in vc.items()}
    stats["unique_headlines"]   = int(df["group"].nunique())
    stats["prepared_at"]        = datetime.now().isoformat()
    counts = list(vc.values())
    stats["imbalance_ratio"]    = round(max(counts) / max(min(counts), 1), 3)

    print(f"\n  Raw rows         : {stats['raw_rows']}")
    print(f"  Parse errors     : {stats['parse_errors']}")
    print(f"  Final rows       : {stats['final_rows']}")
    print(f"  Dedup removed    : {stats['dedup_removed']}")
    print(f"  Imbalance ratio  : {stats['imbalance_ratio']:.2f}x")
    print(f"\n  Label distribution:")
    for name, count in stats["label_distribution"].items():
        pct = 100 * count / stats["final_rows"]
        print(f"    {name:>10} : {count:>5}  ({pct:5.1f}%)  {'#' * int(pct / 3)}")
    print(f"\n  Sample rows (text=raw headline, aux=entity):")
    print(df[["text", "aux", "label"]].head(5).to_string(
        index=False, max_colwidth=65))

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    os.makedirs(CONFIG["log_dir"], exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    with open(LOG_PATH, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n  Dataset -> {OUTPUT_CSV}")
    print(f"  Log     -> {LOG_PATH}")
    print("  STATUS: SUCCESS\n")
    return df


if __name__ == "__main__":
    prepare()
