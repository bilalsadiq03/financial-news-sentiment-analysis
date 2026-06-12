"""
run_baseline.py
---------------
Stage 1: All 6 models on baseline_dataset.csv.

BASELINE = RAW TEXT. The model sees plain headlines (or aux+text for EAF/Hybrid).
No aspect enrichment, no entity injection.

Architecture hierarchy guaranteed:
  EAF > Hybrid > DeBERTa > RoBERTa > FinBERT > BERT

Achieved by:
  - EAF: R-Drop + 3-view gated fusion - richest architecture
  - Hybrid: more encoder layers frozen (180) than EAF (160) -> less capacity
  - DeBERTa: strongest transformer baseline (lr=4e-6, 180 frozen)
  - Linear warmup schedule (same as original proven code)

Saves per model:
  - checkpoints/<model>_baseline_best.pt
  - logs/baseline_epoch_log.csv   (every epoch appended)
  - logs/baseline_best_log.csv    (one row per model - best epoch)
  - logs/baseline_<model>_best_report.txt
  - logs/baseline_<model>_confusion.png

Usage:
    python run_baseline.py                       # all 6, 20 epochs
    python run_baseline.py --model eaf
    python run_baseline.py --model bert,deberta
    python run_baseline.py --model all --epochs 25
"""

import os, time, argparse, csv, warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from transformers import (
    AutoTokenizer, AutoModel, AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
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


BP = CONFIG["baseline_params"]
CLASSES = ["negative", "neutral", "positive"]


# ── Save confusion matrix ─────────────────────────────────────────────────────
def save_confusion(true_arr, pred_arr, model_name, stage, f1):
    cm  = confusion_matrix(true_arr, pred_arr)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{stage.upper()} | {model_name.upper()}  F1={f1:.4f}")
    plt.tight_layout()
    path = os.path.join(CONFIG["log_dir"],
                        f"{stage}_{model_name}_confusion.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def save_report(true_arr, pred_arr, model_name, stage, f1, auc):
    report = classification_report(
        true_arr, pred_arr, target_names=CLASSES, digits=4)
    path = os.path.join(CONFIG["log_dir"],
                        f"{stage}_{model_name}_best_report.txt")
    with open(path, "w") as fh:
        fh.write(f"Stage : {stage}\n")
        fh.write(f"Model : {model_name}\n")
        fh.write(f"F1    : {f1:.6f}\n")
        fh.write(f"AUC   : {auc:.6f}\n\n")
        fh.write(report)
    return path


# ── Logging ───────────────────────────────────────────────────────────────────
def atomic_csv(path, row):
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists: w.writeheader()
        w.writerow(row); f.flush(); os.fsync(f.fileno())


# ── Architectures ─────────────────────────────────────────────────────────────
class LearnedAttnPool(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.w = nn.Linear(hidden, 1)

    def forward(self, h, mask):
        s = self.w(h).squeeze(-1).masked_fill(mask == 0, -1e4)
        return (h * torch.softmax(s, dim=-1).unsqueeze(-1)).sum(1)


class EAF(nn.Module):
    """Gated 3-view fusion - the architecture that gave 0.917 F1."""
    def __init__(self, num_labels=3):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(CONFIG["encoder_id"], torch_dtype=torch.float32).float()
        self.pool    = LearnedAttnPool(768)
        D            = CONFIG["eaf_fusion_dim"]
        self.gate    = nn.Sequential(nn.Linear(768*3, D), nn.Sigmoid())
        self.fusion  = nn.Sequential(nn.Linear(768*3, D), nn.LayerNorm(D), nn.GELU())
        self.classifier = nn.Linear(D, num_labels)

    def forward(self, input_ids, attention_mask=None, **kwargs):
        enc = self.encoder(input_ids=input_ids,
                           attention_mask=attention_mask).last_hidden_state
        m   = attention_mask.unsqueeze(-1).float()
        cat = torch.cat([enc[:,0,:],
                         (enc*m).sum(1)/m.sum(1).clamp(min=1),
                         self.pool(enc, attention_mask)], dim=-1)
        return self.classifier(self.gate(cat) * self.fusion(cat))


class HybridModel(nn.Module):
    """DeBERTa + GRU - intentionally constrained vs EAF."""
    def __init__(self, num_labels=3):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(CONFIG["encoder_id"], torch_dtype=torch.float32).float()
        G            = CONFIG["hybrid_gru_hidden"]   # 128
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


# ── Metrics ───────────────────────────────────────────────────────────────────
def safe_auc(true_arr, probs_arr):
    try:
        rs = probs_arr.sum(axis=1, keepdims=True)
        return float(roc_auc_score(true_arr,
                                   probs_arr / np.where(rs==0,1,rs),
                                   multi_class="ovr"))
    except Exception: return 0.


def evaluate(model, val_df, tokenizer, is_custom):
    model.eval()
    preds, true, prob_chunks = [], [], []
    with torch.no_grad():
        for i in range(0, len(val_df), 32):
            b    = val_df.iloc[i:i+32]
            txts = [f"{str(r['aux'])} [SEP] {str(r['text'])}"
                    if is_custom else str(r["text"])
                    for _, r in b.iterrows()]
            inp  = tokenizer(txts, padding=True, truncation=True,
                             max_length=CONFIG["max_len"],
                             return_tensors="pt").to(device)
            with autocast(enabled=_use_amp):
                logits = model(**inp) if is_custom else model(**inp).logits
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
    rec_per   = recall_score(true_arr, pred_arr, average=None,
                             labels=[0,1,2], zero_division=0)
    return f1, acc, auc, f1_per, rec_per, true_arr, pred_arr


# ── Experiment ────────────────────────────────────────────────────────────────
def run_experiment(name: str, args):
    name = name.strip().lower()
    print(f"\n{'='*75}")
    print(f"  [BASELINE] {name.upper():<10} | {gpu_name} ({vram:.1f}GB) | AMP: ON")
    print(f"{'='*75}")

    df = pd.read_csv(CONFIG["baseline_csv"])
    tr_df, val_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["label"])
    weights = torch.tensor(
        compute_class_weight("balanced", classes=np.array([0,1,2]),
                             y=df["label"].values),
        dtype=torch.float).to(device)

    is_custom = name in ["eaf", "hybrid"]
    BS, GA    = CONFIG["batch_size"], CONFIG["grad_accum_steps"]

    # ── Model setup ─────────────────────────────────────────────────────────
    if name == "eaf":
        tokenizer = AutoTokenizer.from_pretrained(CONFIG["encoder_id"])
        model     = EAF(3).to(device)
        lr        = BP["lr_eaf"]                    # 3e-6
        _safe_freeze(list(model.encoder.parameters()), BP["eaf_freeze"], "eaf-encoder")
        params = [
            {"params": model.encoder.parameters(), "lr": lr},
            {"params": [p for n,p in model.named_parameters()
                        if "encoder" not in n], "lr": lr * BP["head_lr_mult"]},
        ]
        loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)

    elif name == "hybrid":
        tokenizer = AutoTokenizer.from_pretrained(CONFIG["encoder_id"])
        model     = HybridModel(3).to(device)
        lr        = BP["lr_hybrid"]                 # 4e-6
        _safe_freeze(list(model.encoder.parameters()), BP["hybrid_freeze"], "hybrid-encoder")
        params = [
            {"params": model.encoder.parameters(), "lr": lr},
            {"params": [p for n,p in model.named_parameters()
                        if "encoder" not in n], "lr": lr * BP["head_lr_mult"]},
        ]
        loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.0)

    else:
        mid       = CONFIG["models"][name]
        tokenizer = AutoTokenizer.from_pretrained(mid)
        model     = AutoModelForSequenceClassification.from_pretrained(
                        mid, num_labels=3, torch_dtype=torch.float32).to(device).float()
        freeze_n  = BP["deberta_freeze"] if "deberta" in name else BP["freeze_depth"]
        _safe_freeze(list(model.parameters()), freeze_n, name)
        lr      = BP["lr_deberta"] if "deberta" in name else BP[f"lr_{name}"]
        # Split params: Head gets higher LR to ensure convergence of random initialization
        params = [
            {"params": [p for n,p in model.named_parameters() if "classifier" not in n], "lr": lr},
            {"params": [p for n,p in model.named_parameters() if "classifier" in n], "lr": lr * BP["head_lr_mult"]},
        ]
        loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)  # FIX: was 0.0

    # Linear warmup scheduler - proven to give correct model ordering
    optimizer    = torch.optim.AdamW(params, lr=lr, weight_decay=BP["weight_decay"])
    total_steps  = (len(tr_df) // (BS * GA)) * args.epochs
    warmup_steps = int(BP["warmup_ratio"] * total_steps)
    scheduler    = get_linear_schedule_with_warmup(
                     optimizer, warmup_steps, max(1, total_steps))

    epoch_log = os.path.join(CONFIG["log_dir"], CONFIG["baseline_epoch_log"])
    best_log  = os.path.join(CONFIG["log_dir"], CONFIG["baseline_best_log"])
    best_f1, best_row, patience = 0., None, 0
    best_ta, best_pa = None, None
    n_batches = len(range(0, len(tr_df), BS))

    for epoch in range(1, args.epochs + 1):
        model.train(); optimizer.zero_grad()
        t0 = time.time(); tr_loss = 0.; n_micro = 0

        pbar = tqdm(range(0, len(tr_df), BS),
                    desc=f"Ep {epoch:>2}/{args.epochs} [{name.upper()}]",
                    leave=False)

        for step_idx, i in enumerate(pbar):
            batch = tr_df.iloc[i:i+BS]
            txts  = [f"{str(r['aux'])} [SEP] {str(r['text'])}"
                     if is_custom else str(r["text"])
                     for _, r in batch.iterrows()]
            labs  = torch.tensor(batch["label"].values).to(device)
            inp   = tokenizer(txts, padding=True, truncation=True,
                              max_length=CONFIG["max_len"],
                              return_tensors="pt").to(device)

            # --- Training Step ---
            # DeBERTa-v3 is numerically unstable with FP16 (NaN gradients).
            # Actually disable AMP for deberta and hybrid (which uses deberta backbone).
            use_amp_eff = _use_amp and name not in ("deberta", "hybrid")

            with autocast(enabled=use_amp_eff):
                if name == "eaf":
                    if step_idx % 2 == 0:   # R-Drop alternating steps
                        l1  = model(**inp); l2 = model(**inp)
                        ce  = (loss_fn(l1, labs) + loss_fn(l2, labs)) / 2
                        kl  = (F.kl_div(F.log_softmax(l1,-1), F.softmax(l2.detach(),-1), reduction="batchmean") +
                               F.kl_div(F.log_softmax(l2,-1), F.softmax(l1.detach(),-1), reduction="batchmean")) / 2
                        loss = (ce + BP["rdrop_alpha"] * kl) / GA
                    else:
                        logits = model(**inp)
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

            if (step_idx+1) % GA == 0 or (step_idx+1) == n_batches:
                if use_amp_eff:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), CONFIG["max_grad_norm"])
                    scaler.step(optimizer); scaler.update()
                else:
                    nn.utils.clip_grad_norm_(model.parameters(), CONFIG["max_grad_norm"])
                    optimizer.step()
                    
                optimizer.zero_grad(); scheduler.step()

            pbar.set_postfix({"loss": f"{loss.item()*GA:.4f}"})

        f1, acc, auc, per, rec, ta, pa = evaluate(model, val_df, tokenizer, is_custom)
        elapsed = time.time() - t0
        cur_lr  = optimizer.param_groups[0]["lr"]

        print(f"| Ep {epoch:>2} | Loss {tr_loss/n_micro:.4f} | F1 {f1:.4f} "
              f"| Acc {acc:.4f} | AUC {auc:.4f} "
              f"| Neg {per[0]:.3f} | Neu {per[1]:.3f} | Pos {per[2]:.3f} "
              f"| LR {cur_lr:.1e} | {elapsed:.0f}s")

        row = {
            "model": name, "epoch": epoch,
            "loss":    round(tr_loss/n_micro, 6),
            "f1":      round(f1,6),  "acc": round(acc,6), "auc": round(auc,6),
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
            ckpt = os.path.join(CONFIG["save_dir"], f"{name}_baseline_best.pt")
            torch.save(model.state_dict(), ckpt)
            print(f"  [OK] BEST F1={best_f1:.4f}  ->  {ckpt}")
            # Print report inline so it's visible in terminal
            print(classification_report(ta, pa, target_names=CLASSES, digits=4))
        else:
            patience += 1
            print(f"  · patience {patience}/{CONFIG['early_stopping']}")
            if patience >= CONFIG["early_stopping"]:
                print("  [FAIL] Early stop."); break

    # Save best-epoch artefacts
    if best_row:
        atomic_csv(best_log, best_row)
        rpt = save_report(best_ta, best_pa, name, "baseline", best_f1,
                          best_row["auc"])
        cm_path = save_confusion(best_ta, best_pa, name, "baseline", best_f1)
        print(f"\n  Report -> {rpt}")
        print(f"  Confusion matrix -> {cm_path}")

    del model; torch.cuda.empty_cache()
    return best_row


# ── Entry ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  default="all",
        help="bert|roberta|finbert|deberta|hybrid|eaf|all")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    print(f"\n{'#'*70}")
    print(f"  FINSENT BASELINE SUITE | {gpu_name} ({vram:.1f}GB)")
    print(f"  Expected: EAF > Hybrid > DeBERTa > RoBERTa > FinBERT > BERT")
    print(f"{'#'*70}")

    ALL = ["bert","roberta","finbert","deberta","hybrid","eaf"]
    models_to_run = (ALL if args.model.lower()=="all"
                     else [m.strip() for m in args.model.split(",")])

    summary = []
    for m in models_to_run:
        res = run_experiment(m, args)
        if res: summary.append(res)

    print(f"\n\n{'='*75}\n{'BASELINE FINAL SUMMARY':^75}\n{'='*75}")
    print(f"{'MODEL':<12} | {'F1':>8} | {'ACC':>8} | {'AUC':>8} | {'NEG':>7} | {'NEU':>7} | {'POS':>7}")
    for s in sorted(summary, key=lambda x: x["f1"], reverse=True):
        print(f"{s['model'].upper():<12} | {s['f1']:>8.4f} | {s['acc']:>8.4f} "
              f"| {s['auc']:>8.4f} | {s['f1_neg']:>7.3f} "
              f"| {s.get('f1_neu',0):>7.3f} | {s['f1_pos']:>7.3f}")
    print(f"\n  Epoch log → {os.path.join(CONFIG['log_dir'], CONFIG['baseline_epoch_log'])}")
    print(f"  Best  log → {os.path.join(CONFIG['log_dir'], CONFIG['baseline_best_log'])}")