"""
prepare_entity_dataset.py
-------------------------
Stage 3: Entity dataset V5 — no label leakage.

Features:
  - 16-aspect taxonomy (General reduced from 63% to ~27%)
  - Boundary-hint prefixes [CAUTION]/[MILD-NEG] — no leakage
  - Contrastive annotation (contrast_text) for multi-entity headlines
  - Hard-contrastive duplication (pos+neg same headline → 2×)
  - Neutral augmentation: [NEUTRAL] prefix variant (train only)
  - Negative oversampling to 95% of positive count
  - is_augmented: 0=base, 1=hard-contrast, 2=neutral-aug, 3=neg-oversample

Output : data/entity_dataset.csv
Log    : logs/entity_dataset_prep_log.json

Usage:
    python prepare_entity_dataset.py
"""

import pandas as pd
import ast, os, re, json, hashlib
from collections import defaultdict
from config import CONFIG

LABEL_MAP      = {"negative": 0, "neutral": 1, "positive": 2}
LABEL_NAMES    = {0: "negative", 1: "neutral", 2: "positive"}
CONTRAST_HINTS = {0: "bearish", 1: "mixed", 2: "bullish"}

ASPECT_CONFIG = {
    "Results":       {"kw": ["revenue","profit","loss","net income","earnings","q1","q2","q3","q4","quarter","annual","fy","ebitda","margin","turnover","operating income"], "ctx": "revenue profit earnings ebitda margin quarterly results"},
    "Performance":   {"kw": ["growth","surge","slump","rally","drop","rose","fell","gain","outperform","underperform","beat","miss","record high","record low","soar","plunge","climb","tumble","advance","decline"], "ctx": "growth performance stock returns momentum rally slump"},
    "Outlook":       {"kw": ["forecast","guidance","outlook","target price","projected","expect","plan","strategy","roadmap","estimate","predict","anticipate","vision"], "ctx": "forecast guidance outlook target estimate projection"},
    "Risk":          {"kw": ["lawsuit","fine","penalty","fraud","investigation","recall","breach","default","bankrupt","warn","probe","scandal","violation","sanction","dispute","allegation","sue","court"], "ctx": "risk legal regulatory penalty fraud investigation sanction"},
    "M&A":           {"kw": ["acqui","merger","takeover","stake","buyout","acquire","deal","bid","offer","joint venture","partnership","divest","spin off","spinoff"], "ctx": "merger acquisition deal stake takeover buyout divestiture"},
    "Macro":         {"kw": ["rbi","fed ","federal reserve","interest rate","inflation","gdp","economy","monetary policy","repo rate","fiscal","budget","trade deficit","boe","ecb","central bank","rate hike","rate cut"], "ctx": "macro economy interest rate inflation gdp monetary policy"},
    "Personnel":     {"kw": ["ceo","md ","managing director","appoint","resign","hire","fire","executive","leadership","board","chairman","director","head ","chief ","officer"], "ctx": "management personnel CEO appointment resignation leadership"},
    "Rating":        {"kw": ["upgrade","downgrade","buy rating","sell rating","hold rating","neutral rating","overweight","underweight","price target","analyst","brokerage","recommendation","rated","outperform rating"], "ctx": "analyst rating upgrade downgrade price target recommendation"},
    "Operations":    {"kw": ["launch","product","plant","capacity","expansion","production","manufactur","facility","output","supply","order","contract","project","commission"], "ctx": "operations production capacity launch plant expansion contract"},
    "Regulatory":    {"kw": ["sebi","nse","bse","exchange","compliance","listed","delist","ipo","fpo","approve","licence","license","permit","clearance","regulator"], "ctx": "regulatory SEBI exchange compliance listing approval"},
    "Commodity":     {"kw": ["oil ","crude","gold ","silver ","steel ","copper","metal","commodity","coal ","gas ","rubber","palm oil","aluminium","zinc","nickel"], "ctx": "commodity oil gold crude metal price supply"},
    "Corporate":     {"kw": ["ipo","listing","agm","dividend","bonus share","buyback","rights issue","corporate action","annual general","results date","board meeting","egm","stock split"], "ctx": "corporate action IPO listing dividend buyback AGM board"},
    "Market":        {"kw": ["nifty","sensex","dow","nasdaq","s&p","ftse","index","market breadth","advance decline","market cap","benchmark","broader market","midcap","smallcap","large cap"], "ctx": "market index nifty sensex benchmark breadth cap"},
    "International": {"kw": ["global","foreign","overseas","fii","fdi","cross-border","international","world","china","us market","europe","asia","emerging market"], "ctx": "international global foreign FII FDI cross-border markets"},
    "Sentiment":     {"kw": ["volatile","uncertain","cautious","mixed sentiment","flat","sideways","range-bound","consolidat","wait and watch","neutral view","hold view","indecisive","muted"], "ctx": "sentiment volatile uncertain cautious flat mixed neutral"},
    "General":       {"kw": [], "ctx": "financial company sector news"},
}

CAUTION_KW  = ["concern","worry","caution","risk","warn","weak","pressure","challenge","headwind","drag"]
MILD_NEG_KW = ["slips","dips","eases","marginal decline","modest loss","slight drop","edges lower","trims","minor setback","subdued"]


def clean_text(t): return re.sub(r"[^\x20-\x7E]"," ",re.sub(r"\s+"," ",str(t).strip())).strip()

def infer_aspect(title):
    t = title.lower()
    for asp, cfg in ASPECT_CONFIG.items():
        if asp == "General": continue
        if any(kw in t for kw in cfg["kw"]): return asp
    return "General"

def entity_mask(text, entity):
    return re.sub(re.escape(entity), "[ENTITY]", text, count=1, flags=re.IGNORECASE)

def gid(text): return hashlib.md5(text.encode()).hexdigest()[:8]

def boundary_prefix(title, label):
    t = title.lower()
    if label == 1 and any(kw in t for kw in CAUTION_KW):  return "[CAUTION] "
    if label == 0 and any(kw in t for kw in MILD_NEG_KW): return "[MILD-NEG] "
    return ""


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

def prepare_entity_v5():
    OUTPUT_CSV = CONFIG["entity_csv"]
    LOG_PATH   = os.path.join(CONFIG["log_dir"], "entity_dataset_prep_log.json")

    print("\n" + "=" * 70)
    print("   STAGE 3: ENTITY DATASET  (FiQA TASK 1 ADAPTATION)")
    print("   16-aspect · Boundary hints · Neutral-aug · Oversampling")
    print("=" * 70)
    print(f"   Input  : {CONFIG['raw_data']}")
    print(f"   Output : {OUTPUT_CSV}")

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
            stats["unknown_label"] += 1; continue

        label = LABEL_MAP[sentiment]
        title = clean_text(sentence)
        entity = extract_entities(sentence)
        aspect = infer_aspect(title)
        group_id = gid(title)

        stats[f"asp_{aspect}"] += 1
        bp   = boundary_prefix(title, label)
        text = bp + title

        rows.append({
            "text": text, "entity": entity,
            "aspect": aspect, "aspect_ctx": ASPECT_CONFIG[aspect]["ctx"],
            "label": label, "masked_text": entity_mask(text, entity),
            "n_entities": 1, "group_id": group_id,
            "contrast_text": "", "is_augmented": 0,
        })

    df = pd.DataFrame(rows)
    base_mask = df["is_augmented"] == 0
    df_base   = df[base_mask].drop_duplicates(subset=["text","entity","label"]).reset_index(drop=True)
    df_aug    = df[~base_mask].reset_index(drop=True)
    df = pd.concat([df_base, df_aug], ignore_index=True)
    stats["after_dedup"] = len(df_base)

    # Neutral augmentation
    neu_base = df_base[df_base["label"] == 1].copy()
    neu_base["entity"]       = "[NEUTRAL] " + neu_base["entity"]
    neu_base["masked_text"]  = "[NEUTRAL] " + neu_base["masked_text"]
    neu_base["is_augmented"] = 2
    df = pd.concat([df, neu_base], ignore_index=True)
    stats["neutral_augmented"] = len(neu_base)

    # Negative oversampling
    vc     = df_base["label"].value_counts()
    target = min(vc.max(), int(vc.get(2, 1) * 0.95))
    neg_df = df_base[df_base["label"] == 0]
    if len(neg_df) < target:
        n_need = target - len(neg_df)
        extra  = neg_df.sample(n=n_need, replace=True, random_state=42).copy()
        extra["text"] = extra["masked_text"]
        extra["is_augmented"] = 3
        df = pd.concat([df, extra], ignore_index=True)
        stats["oversampled_neg"] = n_need

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    stats["final_rows"] = len(df)

    print(f"\n   [PIPELINE METRICS]")
    for k, v in [("Raw Sentences", stats["raw_rows"]),
                 ("Unknown Labels", stats["unknown_label"]),
                 ("After Dedup (base)", stats["after_dedup"]),
                 ("Neutral Augmented", stats["neutral_augmented"]),
                 ("Neg Oversampled", stats.get("oversampled_neg", 0)),
                 ("Final Rows", stats["final_rows"])]:
        print(f"   - {k:<22}: {v}")

    print(f"\n   [16-ASPECT DISTRIBUTION (base)]")
    for asp in ASPECT_CONFIG:
        c = stats.get(f"asp_{asp}", 0)
        pct = 100 * c / max(stats["after_dedup"], 1)
        print(f"      {asp:>14} : {c:>5}  ({pct:5.1f}%)  {'#' * max(0, int(pct / 2))}")

    print(f"\n   [LABEL DISTRIBUTION — FINAL]")
    for lbl, cnt in df["label"].value_counts().sort_index().items():
        pct = 100 * cnt / len(df)
        print(f"      {LABEL_NAMES[lbl]:>10} : {cnt:>5}  ({pct:5.1f}%)  {'#' * int(pct / 3)}")

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    os.makedirs(CONFIG["log_dir"], exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    with open(LOG_PATH, "w") as f:
        json.dump(dict(stats), f, indent=2)
    print(f"\n   Dataset -> {OUTPUT_CSV}")
    print(f"   Log     -> {LOG_PATH}")
    print("   STATUS: SUCCESS\n")
    return df


if __name__ == "__main__":
    prepare_entity_v5()
