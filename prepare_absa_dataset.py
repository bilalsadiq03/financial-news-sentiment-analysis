"""
prepare_absa_dataset.py
-----------------------
Stage 2: ABSA dataset from SEntFiN.csv.
12-aspect taxonomy + aspect_ctx keyword strings.

Output : data/absa_dataset.csv
Log    : logs/absa_dataset_prep_log.json

Usage:
    python prepare_absa_dataset.py
"""

import pandas as pd
import ast, os, re, json
from collections import defaultdict
from config import CONFIG

LABEL_MAP   = {"negative": 0, "neutral": 1, "positive": 2}
LABEL_NAMES = {0: "negative", 1: "neutral", 2: "positive"}

ASPECT_CONFIG = {
    "Results":     {"kw": ["revenue","profit","loss","net income","earnings","q1","q2","q3","q4","quarter","annual","fy","ebitda","margin","turnover","operating income"], "ctx": "revenue profit earnings ebitda margin quarterly results"},
    "Performance": {"kw": ["growth","surge","slump","rally","drop","rose","fell","gain","outperform","underperform","beat","miss","record high","record low","soar","plunge","climb","tumble","advance","decline"], "ctx": "growth performance stock returns momentum rally slump"},
    "Outlook":     {"kw": ["forecast","guidance","outlook","target price","projected","expect","plan","strategy","roadmap","estimate","predict","anticipate","vision"], "ctx": "forecast guidance outlook target estimate projection"},
    "Risk":        {"kw": ["lawsuit","fine","penalty","fraud","investigation","recall","breach","default","bankrupt","warn","probe","scandal","violation","sanction","dispute"], "ctx": "risk legal regulatory penalty fraud investigation sanction"},
    "M&A":         {"kw": ["acqui","merger","takeover","stake","buyout","acquire","deal","bid","offer","joint venture","partnership","divest","spin off","spinoff"], "ctx": "merger acquisition deal stake takeover buyout divestiture"},
    "Macro":       {"kw": ["rbi","fed ","federal reserve","interest rate","inflation","gdp","economy","monetary policy","repo rate","fiscal","budget","trade deficit","boe","ecb","central bank","rate hike","rate cut"], "ctx": "macro economy interest rate inflation gdp monetary policy"},
    "Personnel":   {"kw": ["ceo","md ","managing director","appoint","resign","hire","fire","executive","leadership","board","chairman","director","head ","chief ","officer"], "ctx": "management personnel CEO appointment resignation leadership"},
    "Rating":      {"kw": ["upgrade","downgrade","buy rating","sell rating","hold rating","neutral rating","overweight","underweight","price target","analyst","brokerage","recommendation","rated"], "ctx": "analyst rating upgrade downgrade price target recommendation"},
    "Operations":  {"kw": ["launch","product","plant","capacity","expansion","production","manufactur","facility","output","supply","order","contract","project","commission"], "ctx": "operations production capacity launch plant expansion contract"},
    "Regulatory":  {"kw": ["sebi","nse","bse","exchange","compliance","listed","delist","ipo","fpo","approve","licence","license","permit","clearance","regulator"], "ctx": "regulatory SEBI exchange compliance listing approval"},
    "Commodity":   {"kw": ["oil ","crude","gold ","silver ","steel ","copper","metal","commodity","coal ","gas ","rubber","palm oil","aluminium","zinc","nickel"], "ctx": "commodity oil gold crude metal price supply"},
    "General":     {"kw": [], "ctx": "financial company sector news"},
}


def clean_text(t): return re.sub(r"[^\x20-\x7E]"," ",re.sub(r"\s+"," ",str(t).strip())).strip()

def infer_aspect(title):
    t = title.lower()
    for asp, cfg in ASPECT_CONFIG.items():
        if asp == "General": continue
        if any(kw in t for kw in cfg["kw"]): return asp
    return "General"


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
    words = text.split()
    candidates = []
    for i, word in enumerate(words):
        clean_word = re.sub(r"[^\w]", "", word)
        if not clean_word: continue
        if clean_word[0].isupper() and clean_word.lower() not in FINANCIAL_STOPWORDS:
            if i == 0:
                if len(clean_word) > 3: candidates.append(clean_word)
            else:
                candidates.append(clean_word)
    if candidates:
        return candidates[0]
    return "Market"


def prepare_absa():
    OUTPUT_CSV = CONFIG["absa_csv"]
    LOG_PATH   = os.path.join(CONFIG["log_dir"], "absa_dataset_prep_log.json")

    print("\n" + "=" * 65)
    print("  STAGE 2: ABSA DATASET  (FiQA TASK 1 ADAPTATION)")
    print("=" * 65)
    print(f"  Input  : {CONFIG['raw_data']}")
    print(f"  Output : {OUTPUT_CSV}")

    if not os.path.exists(CONFIG["raw_data"]):
        raise FileNotFoundError(CONFIG["raw_data"])

    df_raw = pd.read_csv(CONFIG["raw_data"])
    rows   = []
    stats  = defaultdict(int)
    stats["raw_rows"] = len(df_raw)

    for _, row in df_raw.iterrows():
        sentence = str(row.get("Sentence", "")).strip()
        sentiment = str(row.get("Sentiment", "")).strip().lower()

        if not sentence or len(sentence) < 5:
            continue
        
        if sentiment not in LABEL_MAP:
            stats["unknown_label"] += 1
            continue

        title  = clean_text(sentence)
        entity = extract_entities(sentence)
        aspect = infer_aspect(title)

        stats[f"asp_{aspect}"] += 1
        rows.append({
            "text":       title,
            "entity":     entity,
            "aspect":     aspect,
            "aspect_ctx": ASPECT_CONFIG[aspect]["ctx"],
            "label":      LABEL_MAP[sentiment],
        })

    df_base = pd.DataFrame(rows).drop_duplicates(subset=["text","entity","aspect","label"])
    df_base = df_base.copy()
    df_base["is_augmented"] = 0   # base rows — safe for val set
    stats["after_dedup"] = len(df_base)

    # ── Negative oversampling — flagged, kept separate from base ───────────────
    # CRITICAL: oversampled rows are flagged is_augmented=1.
    # run_absa splits train/val on BASE rows only, then appends aug to TRAIN only.
    # This prevents val contamination which caused unreliable metric reporting.
    neg_base = df_base[df_base["label"] == 0]
    pos_base = df_base[df_base["label"] == 2]
    target_neg = int(len(pos_base) * 0.60)
    aug_rows = []
    if len(neg_base) < target_neg:
        n_extra = target_neg - len(neg_base)
        extra = neg_base.sample(n=n_extra, replace=True, random_state=42).copy()
        extra["is_augmented"] = 1
        aug_rows.append(extra)
        stats["oversampled_neg"] = n_extra
        print(f"  Neg oversample : {len(neg_base)} → {target_neg}  (+{n_extra} aug rows, flagged)")

    df_aug = pd.concat(aug_rows, ignore_index=True) if aug_rows else pd.DataFrame()
    df     = pd.concat([df_base, df_aug], ignore_index=True)
    df     = df.sample(frac=1, random_state=42).reset_index(drop=True)
    stats["final_rows"]      = len(df)
    stats["base_rows"]       = len(df_base)
    stats["augmented_rows"]  = len(df_aug)
    # ── end oversampling ───────────────────────────────────────────────────────

    print(f"\n  Raw Rows     : {stats['raw_rows']}")
    print(f"  Base rows    : {stats['base_rows']}  (is_augmented=0 — val-safe)")
    print(f"  Aug rows     : {stats['augmented_rows']}  (is_augmented=1 — train only)")
    print(f"  Final Rows   : {stats['final_rows']}")
    print(f"\n  Aspect distribution:")
    for asp in ASPECT_CONFIG:
        c = stats.get(f"asp_{asp}", 0)
        pct = 100 * c / max(stats["final_rows"], 1)
        print(f"    {asp:>14} : {c:>5}  ({pct:5.1f}%)  {'#' * max(0, int(pct / 3))}")
    print(f"\n  Label distribution:")
    for lbl, cnt in df["label"].value_counts().sort_index().items():
        pct = 100 * cnt / len(df)
        print(f"    {LABEL_NAMES[lbl]:>10} : {cnt:>5}  ({pct:5.1f}%)  {'#' * int(pct / 3)}")

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    os.makedirs(CONFIG["log_dir"], exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    with open(LOG_PATH, "w") as f:
        json.dump(dict(stats), f, indent=2)
    print(f"\n  Dataset -> {OUTPUT_CSV}")
    print(f"  Log     -> {LOG_PATH}")
    print("  STATUS: SUCCESS\n")
    return df


if __name__ == "__main__":
    prepare_absa()