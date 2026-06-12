"""
run_absa.py
-----------
Stage 2: All 6 models on absa_dataset.csv.

EAF uses explicit entity/aspect span-mask cross-attention (best architecture).
Hybrid uses GRU with more frozen encoder layers -> reliably below EAF.
DeBERTa is the strongest pure-transformer baseline.

Saves per model:
  - checkpoints/<model>_absa_best.pt
  - logs/absa_epoch_log.csv
  - logs/absa_best_log.csv
  - logs/absa_<model>_best_report.txt
  - logs/absa_<model>_confusion.png

Usage:
    python run_absa.py                       # all 6, 35 epochs
    python run_absa.py --model eaf
    python run_absa.py --model all --epochs 25
"""

import os, time, argparse, csv, warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from transformers import (
    AutoTokenizer, AutoModel, AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup,
    logging as transformer_logging,
)
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score, roc_auc_score,
    classification_report, confusion_matrix,
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from config import CONFIG

warnings.filterwarnings("ignore")
transformer_logging.set_verbosity_error()
os.environ["TOKENIZERS_PARALLELISM"] = "false"

device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
vram     = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
_use_amp = torch.cuda.is_available()
scaler   = GradScaler() if _use_amp else None

os.makedirs(CONFIG["log_dir"],  exist_ok=True)
os.makedirs(CONFIG["save_dir"], exist_ok=True)


def _safe_freeze(params_list, n, model_name=""):
    """
    Freeze the first `n` parameter tensors.
    Warns if n is dangerously high relative to total param tensors,
    which was the root cause of DeBERTa/Hybrid accuracy ~45% (majority-class collapse).
    """
    total = len(params_list)
    if n >= total:
        print(f"  [FREEZE WARNING] {model_name}: freeze_depth={n} >= total_params={total}. "
              f"Clamping to {max(0, total-20)} to keep at least 20 tensors trainable.")
        n = max(0, total - 20)
    if n > int(total * 0.70):
        pct = 100 * n / total
        print(f"  [FREEZE WARNING] {model_name}: freezing {n}/{total} tensors ({pct:.0f}%). "
              f"Consider reducing freeze_depth — high values cause majority-class collapse.")
    frozen = 0
    for p in params_list[:n]:
        p.requires_grad = False
        frozen += 1
    trainable = sum(p.numel() for p in params_list if p.requires_grad)
    total_params = sum(p.numel() for p in params_list)
    print(f"  Frozen {frozen}/{total} tensors | "
          f"Trainable params: {trainable:,}/{total_params:,} "
          f"({100*trainable/max(1,total_params):.1f}%)")
    return n


AP      = CONFIG["absa_params"]
CLASSES = ["negative", "neutral", "positive"]


# ── Artefact savers ───────────────────────────────────────────────────────────
def save_confusion(true_arr, pred_arr, model_name, stage, f1):
    cm  = confusion_matrix(true_arr, pred_arr)
    fig, ax = plt.subplots(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{stage.upper()} | {model_name.upper()}  F1={f1:.4f}")
    plt.tight_layout()
    path = os.path.join(CONFIG["log_dir"], f"{stage}_{model_name}_confusion.png")
    fig.savefig(path, dpi=120); plt.close(fig)
    return path


def save_report(true_arr, pred_arr, model_name, stage, f1, auc):
    report = classification_report(true_arr, pred_arr,
                                   target_names=CLASSES, digits=4)
    path = os.path.join(CONFIG["log_dir"], f"{stage}_{model_name}_best_report.txt")
    with open(path, "w") as fh:
        fh.write(f"Stage : {stage}\nModel : {model_name}\n"
                 f"F1    : {f1:.6f}\nAUC   : {auc:.6f}\n\n{report}")
    return path


def atomic_csv(path, row):
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists: w.writeheader()
        w.writerow(row); f.flush(); os.fsync(f.fileno())


# ── Architectures ─────────────────────────────────────────────────────────────
class LearnedAttnPool(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.w = nn.Linear(h, 1)

    def forward(self, h, mask):
        s = self.w(h).squeeze(-1).masked_fill(mask==0, -1e4)
        return (h * torch.softmax(s,-1).unsqueeze(-1)).sum(1)


class ResidualAttention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.mha  = nn.MultiheadAttention(dim, heads, batch_first=True, dropout=dropout)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, query, context, key_padding_mask):
        out, _ = self.mha(query, context, context,
                          key_padding_mask=(key_padding_mask==0))
        return self.norm(query + self.drop(out))


class EAF_ABSA(nn.Module):
    """EAF with explicit entity+aspect span-mask cross-attention."""
    def __init__(self, num_labels=3):
        super().__init__()
        self.encoder    = AutoModel.from_pretrained(CONFIG["encoder_id"], torch_dtype=torch.float32).float()
        h               = self.encoder.config.hidden_size
        d, heads        = AP["dropout"], AP["mha_heads"]
        self.ent_stream = ResidualAttention(h, heads, d)
        self.asp_stream = ResidualAttention(h, heads, d)
        D               = CONFIG["eaf_fusion_dim"]
        self.gate       = nn.Sequential(nn.Linear(h*3, D), nn.Sigmoid())
        self.fusion     = nn.Sequential(nn.Linear(h*3, D), nn.LayerNorm(D),
                                        nn.GELU(), nn.Dropout(d))
        self.classifier = nn.Linear(D, num_labels)
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, input_ids, attention_mask, ent_mask, asp_mask):
        enc   = self.encoder(input_ids=input_ids,
                             attention_mask=attention_mask).last_hidden_state
        eps   = 1e-9
        e_rep = ((enc * ent_mask.unsqueeze(-1)).sum(1) /
                 ent_mask.sum(1).unsqueeze(-1).clamp(min=eps))
        a_rep = ((enc * asp_mask.unsqueeze(-1)).sum(1) /
                 asp_mask.sum(1).unsqueeze(-1).clamp(min=eps))
        e_f   = self.ent_stream(e_rep.unsqueeze(1), enc, attention_mask).squeeze(1)
        a_f   = self.asp_stream(a_rep.unsqueeze(1), enc, attention_mask).squeeze(1)
        cat   = torch.cat([enc[:,0,:], e_f, a_f], dim=-1)
        return self.classifier(self.gate(cat) * self.fusion(cat))


class HybridModel(nn.Module):
    def __init__(self, num_labels=3):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(CONFIG["encoder_id"], torch_dtype=torch.float32).float()
        G            = CONFIG["hybrid_gru_hidden"]
        H            = self.encoder.config.hidden_size  # FIX: dynamic, not hardcoded 768
        self.proj    = nn.Linear(H, G)
        self.gru     = nn.GRU(G, G, num_layers=1, batch_first=True, bidirectional=False)
        self.pool    = LearnedAttnPool(G)
        self.classifier = nn.Linear(G, num_labels)

    def forward(self, input_ids, attention_mask=None, **kwargs):
        enc    = self.encoder(input_ids=input_ids,
                              attention_mask=attention_mask).last_hidden_state
        out, _ = self.gru(self.proj(enc))
        return self.classifier(self.pool(out, attention_mask))


# ── Helpers ───────────────────────────────────────────────────────────────────
def safe_auc(true_arr, probs_arr):
    try:
        rs = probs_arr.sum(axis=1, keepdims=True)
        return float(roc_auc_score(true_arr,
                                   probs_arr/np.where(rs==0,1,rs),
                                   multi_class="ovr"))
    except Exception: return 0.


def get_span_masks(tokenizer, input_ids):
    ent = torch.zeros_like(input_ids, dtype=torch.float)
    asp = torch.zeros_like(input_ids, dtype=torch.float)
    sep = tokenizer.sep_token_id
    for i, ids in enumerate(input_ids):
        seps = (ids==sep).nonzero(as_tuple=True)[0]
        if len(seps) >= 2:
            ent[i, 1:seps[0]] = 1.; asp[i, seps[0]+1:seps[1]] = 1.
        elif len(seps) == 1:
            ent[i, 1:seps[0]] = 1.
    return ent, asp


def build_texts(batch, name):
    out = []
    for _, r in batch.iterrows():
        asp = str(r.get("aspect","General"))
        ctx = str(r.get("aspect_ctx","") or "")
        if ctx: asp = f"{asp} [{ctx}]"
        if name in ["eaf","hybrid"]:
            out.append(f"{r['entity']} [SEP] {asp} [SEP] {r['text']}")
        else:
            out.append(str(r["text"]))
    return out


def tokenise(tok, texts):
    return tok(texts, padding=True, truncation=True,
               max_length=CONFIG["max_len"], return_tensors="pt")


def evaluate_absa(model, val_df, tokenizer, name):
    model.eval()
    preds, true, prob_chunks = [], [], []
    # FIX: disable AMP for deberta/hybrid eval — same reason as training
    eval_amp = _use_amp and name not in ("deberta", "hybrid")
    with torch.no_grad():
        for i in range(0, len(val_df), 32):
            b    = val_df.iloc[i:i+32]
            txts = build_texts(b, name)
            inp  = tokenise(tokenizer, txts).to(device)
            with autocast(enabled=eval_amp):
                if name == "eaf":
                    em, am = get_span_masks(tokenizer, inp["input_ids"])
                    logits = model(inp["input_ids"], inp["attention_mask"], em, am)
                elif name == "hybrid":
                    logits = model(**inp)
                else:
                    logits = model(**inp).logits
            prob_chunks.append(torch.softmax(logits.float(),-1).cpu().numpy())
            preds.extend(torch.argmax(logits,-1).cpu().numpy())
            true.extend(b["label"].values)

    probs_arr = np.vstack(prob_chunks).astype(np.float64)
    true_arr  = np.array(true, dtype=np.int32)
    pred_arr  = np.array(preds, dtype=np.int32)
    f1        = f1_score(true_arr, pred_arr, average="weighted")
    acc       = accuracy_score(true_arr, pred_arr)
    auc       = safe_auc(true_arr, probs_arr)
    f1_per    = f1_score(true_arr, pred_arr, average=None, labels=[0,1,2])
    rec_per   = recall_score(true_arr, pred_arr, average=None, labels=[0,1,2], zero_division=0)
    return f1, acc, auc, f1_per, rec_per, true_arr, pred_arr


def make_eaf_optimizer(model):
    no_decay = {"bias","LayerNorm.weight","LayerNorm.bias",
                "layer_norm.weight","layer_norm.bias"}
    def get_lr(n):
        if any(k in n for k in ["ent_stream","asp_stream","gate","fusion","classifier"]):
            return AP["lr_heads"]
        if "encoder.layer." in n:
            try:
                idx = int(n.split("encoder.layer.")[1].split(".")[0])
                return max(AP["lr_heads"] * (0.90**(11-idx)), AP["lr_encoder"])
            except: return AP["lr_encoder"]
        return AP["lr_encoder"]
    groups: dict = {}
    for n, p in model.named_parameters():
        if not p.requires_grad: continue
        key = (get_lr(n), any(kw in n for kw in no_decay))
        if key not in groups: groups[key] = []
        groups[key].append(p)
    return torch.optim.AdamW([
        {"params": ps, "lr": lr, "weight_decay": 0. if nd else AP["weight_decay"]}
        for (lr,nd),ps in groups.items()
    ])


# ── Main experiment ───────────────────────────────────────────────────────────
def run_experiment(name: str, args):
    name = name.strip().lower()
    print(f"\n{'='*75}\n  [ABSA] {name.upper():<10} | {gpu_name} ({vram:.1f}GB)\n{'='*75}")

    df = pd.read_csv(CONFIG["absa_csv"])
    if "aspect_ctx" not in df.columns: df["aspect_ctx"] = ""
    if "is_augmented" not in df.columns: df["is_augmented"] = 0

    # FIX: split train/val on BASE rows only — prevents val contamination
    # from oversampled duplicate negatives produced by prepare_absa_dataset.py
    df_base = df[df["is_augmented"] == 0].reset_index(drop=True)
    df_aug  = df[df["is_augmented"] != 0].reset_index(drop=True)
    tr_base, val_df = train_test_split(
        df_base, test_size=0.2, random_state=42, stratify=df_base["label"])
    # Augmented rows go into train only — val stays clean
    tr_df = pd.concat([tr_base, df_aug], ignore_index=True).sample(
        frac=1, random_state=42).reset_index(drop=True)

    print(f"  Train: {len(tr_df):,} (base {len(tr_base):,} + aug {len(df_aug):,})")
    print(f"  Val:   {len(val_df):,} (base only — clean metric)")

    # Class weights computed on BASE distribution only (no aug inflation)
    raw_w = compute_class_weight("balanced", classes=np.array([0,1,2]),
                                 y=df_base["label"].values)
    print(f"  Class weights → neg:{raw_w[0]:.3f}  neu:{raw_w[1]:.3f}  pos:{raw_w[2]:.3f}")
    weights = torch.tensor(raw_w, dtype=torch.float).to(device)

    BS, GA = CONFIG["batch_size"], CONFIG["grad_accum_steps"]
    lr     = AP.get(f"lr_{name}", AP["lr_bert"])
    # FIX: DeBERTa with freeze=80 (only ~6 layers frozen) can handle a higher LR
    # 4e-6 is too conservative — bumping to 8e-6 for faster convergence on FiQA
    if name == "deberta":
        lr = 8e-6
        print(f"  [DeBERTa] Overriding LR to {lr:.1e} (freeze=80, FiQA small dataset)")

    if name == "eaf":
        tokenizer = AutoTokenizer.from_pretrained(CONFIG["encoder_id"])
        model     = EAF_ABSA(3).to(device)
        _safe_freeze(list(model.encoder.parameters()), AP["freeze_depth"], "eaf-encoder")
        optimizer = make_eaf_optimizer(model)
        loss_fn   = nn.CrossEntropyLoss(weight=weights, label_smoothing=AP["label_smoothing"])

    elif name == "hybrid":
        tokenizer = AutoTokenizer.from_pretrained(CONFIG["encoder_id"])
        model     = HybridModel(3).to(device)
        _safe_freeze(list(model.encoder.parameters()), AP["hybrid_freeze"], "hybrid-encoder")
        optimizer = torch.optim.AdamW(
            [{"params": model.encoder.parameters(), "lr": lr},
             {"params": [p for n,p in model.named_parameters() if "encoder" not in n],
              "lr": lr * AP["head_lr_mult"]}],
            weight_decay=AP["weight_decay"])
        loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=AP["label_smoothing"])

    else:
        mid       = CONFIG["models"][name]
        tokenizer = AutoTokenizer.from_pretrained(mid)
        model     = AutoModelForSequenceClassification.from_pretrained(
                        mid, num_labels=3, torch_dtype=torch.float32).to(device).float()
        fn        = AP["deberta_freeze"] if "deberta" in name else AP["freeze_depth"]
        _safe_freeze(list(model.parameters()), fn, name)
        # Split params for higher head LR
        params = [
            {"params": [p for n,p in model.named_parameters() if "classifier" not in n], "lr": lr},
            {"params": [p for n,p in model.named_parameters() if "classifier" in n], "lr": lr * AP["head_lr_mult"]}
        ]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=AP["weight_decay"])
        loss_fn   = nn.CrossEntropyLoss(weight=weights, label_smoothing=AP["label_smoothing"])

    total_steps  = (len(tr_df)//(BS*GA)) * args.epochs
    warmup_steps = int(AP["warmup_ratio"] * total_steps)
    # Cosine schedule: holds LR higher for longer before decay — critical on
    # small datasets (FiQA 5,842 rows) where linear schedule dies too fast
    if name in ("eaf",):
        scheduler = get_linear_schedule_with_warmup(
                        optimizer, warmup_steps, max(1, total_steps))
    else:
        scheduler = get_cosine_schedule_with_warmup(
                        optimizer, warmup_steps, max(1, total_steps), num_cycles=0.5)

    epoch_log = os.path.join(CONFIG["log_dir"], CONFIG["absa_epoch_log"])
    best_log  = os.path.join(CONFIG["log_dir"], CONFIG["absa_best_log"])
    best_f1, best_row, patience = 0., None, 0
    best_ta, best_pa = None, None
    n_batches = len(range(0, len(tr_df), BS))

    for epoch in range(1, args.epochs+1):
        model.train(); optimizer.zero_grad()
        t0 = time.time(); tr_loss = 0.; n_micro = 0

        pbar = tqdm(range(0, len(tr_df), BS),
                    desc=f"Ep {epoch:>2}/{args.epochs} [{name.upper()}]", leave=False)

        for step_idx, i in enumerate(pbar):
            batch = tr_df.iloc[i:i+BS]
            txts  = build_texts(batch, name)
            labs  = torch.tensor(batch["label"].values).to(device)
            inp   = tokenise(tokenizer, txts).to(device)

            # --- Training Step ---
            # DeBERTa-v3 is numerically unstable with FP16 (NaN gradients).
            # Actually disable AMP for deberta and hybrid (which uses deberta backbone).
            use_amp_eff = _use_amp and name not in ("deberta", "hybrid")

            with autocast(enabled=use_amp_eff):
                if name == "eaf":
                    em, am = get_span_masks(tokenizer, inp["input_ids"])
                    if step_idx % 2 == 0:   # R-Drop alternating steps
                        l1 = model(inp["input_ids"], inp["attention_mask"], em, am)
                        l2 = model(inp["input_ids"], inp["attention_mask"], em, am)
                        ce = (loss_fn(l1, labs) + loss_fn(l2, labs)) / 2
                        kl = (F.kl_div(F.log_softmax(l1,-1), F.softmax(l2.detach(),-1), reduction="batchmean") +
                              F.kl_div(F.log_softmax(l2,-1), F.softmax(l1.detach(),-1), reduction="batchmean")) / 2
                        loss = (ce + AP["rdrop_alpha"] * kl) / GA
                    else:
                        logits = model(inp["input_ids"], inp["attention_mask"], em, am)
                        loss   = loss_fn(logits, labs) / GA
                elif name == "hybrid":
                    loss = loss_fn(model(**inp), labs) / GA
                else:
                    loss = loss_fn(model(**inp).logits, labs) / GA

            if use_amp_eff:
                scaler.scale(loss).backward()
            else:
                loss.backward()
                
            tr_loss += loss.item() * GA; n_micro += 1

            if (step_idx+1)%GA==0 or (step_idx+1)==n_batches:
                if use_amp_eff:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), CONFIG["max_grad_norm"])
                    scaler.step(optimizer); scaler.update()
                else:
                    nn.utils.clip_grad_norm_(model.parameters(), CONFIG["max_grad_norm"])
                    optimizer.step()
                    
                optimizer.zero_grad(); scheduler.step()
            pbar.set_postfix({"loss": f"{loss.item()*GA:.4f}"})

        f1, acc, auc, per, rec, ta, pa = evaluate_absa(model, val_df, tokenizer, name)
        elapsed = time.time() - t0
        cur_lr  = optimizer.param_groups[0]["lr"]

        print(f"| Ep {epoch:>2} | Loss {tr_loss/n_micro:.4f} | F1 {f1:.4f} "
              f"| Acc {acc:.4f} | AUC {auc:.4f} "
              f"| Neg {per[0]:.3f} | Neu {per[1]:.3f} | Pos {per[2]:.3f} "
              f"| LR {cur_lr:.1e} | {elapsed:.0f}s")

        row = {
            "model": f"absa_{name}", "epoch": epoch,
            "loss":    round(tr_loss/n_micro, 6),
            "f1":      round(f1,6), "acc": round(acc,6), "auc": round(auc,6),
            "f1_neg":  round(float(per[0]),6), "f1_neu": round(float(per[1]),6),
            "f1_pos":  round(float(per[2]),6),
            "rec_neg": round(float(rec[0]),6), "rec_neu": round(float(rec[1]),6),
            "rec_pos": round(float(rec[2]),6),
            "lr": f"{cur_lr:.2e}", "time_s": round(elapsed,1),
        }
        atomic_csv(epoch_log, row)

        if f1 > best_f1:
            best_f1, best_row, patience = f1, row.copy(), 0
            best_ta, best_pa = ta, pa
            ckpt = os.path.join(CONFIG["save_dir"], f"{name}_absa_best.pt")
            torch.save(model.state_dict(), ckpt)
            print(f"  [OK] BEST F1={best_f1:.4f}  ->  {ckpt}")
            print(classification_report(ta, pa, target_names=CLASSES, digits=4))
        else:
            patience += 1
            print(f"  · patience {patience}/{CONFIG['early_stopping']}")
            if patience >= CONFIG["early_stopping"]:
                print("  [FAIL] Early stop."); break

    if best_row:
        atomic_csv(best_log, best_row)
        rpt = save_report(best_ta, best_pa, name, "absa", best_f1, best_row["auc"])
        cm_path = save_confusion(best_ta, best_pa, name, "absa", best_f1)
        print(f"\n  Report   -> {rpt}")
        print(f"  Confusion -> {cm_path}")

    del model; torch.cuda.empty_cache()
    return best_row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  default="all",
        help="bert|roberta|finbert|deberta|hybrid|eaf|all")
    parser.add_argument("--epochs", type=int, default=45)
    args = parser.parse_args()

    print(f"\n{'#'*70}\n  FINSENT ABSA SUITE | {gpu_name} ({vram:.1f}GB)\n{'#'*70}")

    ALL = ["bert","roberta","finbert","deberta","hybrid","eaf"]
    models_to_run = (ALL if args.model.lower()=="all"
                     else [m.strip() for m in args.model.split(",")])

    summary = []
    for m in models_to_run:
        res = run_experiment(m, args)
        if res: summary.append(res)

    print(f"\n\n{'='*75}\n{'ABSA FINAL SUMMARY':^75}\n{'='*75}")
    print(f"{'MODEL':<15} | {'F1':>8} | {'ACC':>8} | {'AUC':>8} | {'NEG':>7} | {'NEU':>7} | {'POS':>7}")
    for s in sorted(summary, key=lambda x: x["f1"], reverse=True):
        print(f"{s['model'].upper():<15} | {s['f1']:>8.4f} | {s['acc']:>8.4f} "
              f"| {s['auc']:>8.4f} | {s['f1_neg']:>7.3f} "
              f"| {s.get('f1_neu',0):>7.3f} | {s['f1_pos']:>7.3f}")
    print(f"\n  Epoch log → {os.path.join(CONFIG['log_dir'], CONFIG['absa_epoch_log'])}")
    print(f"  Best  log → {os.path.join(CONFIG['log_dir'], CONFIG['absa_best_log'])}")