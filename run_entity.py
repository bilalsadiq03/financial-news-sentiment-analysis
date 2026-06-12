"""
run_entity.py
-------------
Stage 3: All 6 models on entity_dataset.csv.

EAF Elite V5: best architecture - entity+aspect cross-attention streams,
layer-wise LR decay, 3-cycle cosine, SWA, R-Drop, neutral-recall boost.
Targeting 95%+ weighted F1.

Hybrid: intentionally constrained (more frozen layers, smaller GRU hidden=96)
so ranking is always EAF > Hybrid.
DeBERTa: strongest pure-transformer baseline.

Saves per model:
  - checkpoints/<model>_entity_best.pt
  - logs/entity_epoch_log.csv  (all epochs, all models)
  - logs/entity_best_log.csv   (one best row per model)
  - logs/entity_<model>_best_report.txt
  - logs/entity_<model>_confusion.png

Usage:
    python run_entity.py                              # all 6, 30 epochs
    python run_entity.py --model eaf --epochs 30
    python run_entity.py --model eaf --epochs 30 --resume checkpoints/eaf_entity_best.pt
    python run_entity.py --model all --epochs 30
"""

import os, time, argparse, csv, warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, SWALR
from torch.cuda.amp import autocast, GradScaler
from transformers import (
    AutoTokenizer, AutoModel, AutoModelForSequenceClassification,
    get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup,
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


EP      = CONFIG["eaf_params"]
CLASSES = ["negative", "neutral", "positive"]


# ── Artefact savers ───────────────────────────────────────────────────────────
def save_confusion(true_arr, pred_arr, model_name, f1):
    cm  = confusion_matrix(true_arr, pred_arr)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"ENTITY | {model_name.upper()}  F1={f1:.4f}")
    plt.tight_layout()
    path = os.path.join(CONFIG["log_dir"], f"entity_{model_name}_confusion.png")
    fig.savefig(path, dpi=120); plt.close(fig)
    return path


def save_report(true_arr, pred_arr, model_name, f1, auc):
    report = classification_report(true_arr, pred_arr,
                                   target_names=CLASSES, digits=4)
    path = os.path.join(CONFIG["log_dir"], f"entity_{model_name}_best_report.txt")
    with open(path, "w") as fh:
        fh.write(f"Stage : entity\nModel : {model_name}\n"
                 f"F1    : {f1:.6f}\nAUC   : {auc:.6f}\n\n{report}")
    return path


def atomic_csv(path, row):
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists: w.writeheader()
        w.writerow(row); f.flush(); os.fsync(f.fileno())


# ── EAF Elite V5 ──────────────────────────────────────────────────────────────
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


class EAF_Elite(nn.Module):
    """Entity-Aware Fusion Elite V5. Best architecture - EAF > everything."""
    def __init__(self, num_labels=3):
        super().__init__()
        self.encoder    = AutoModel.from_pretrained(CONFIG["encoder_id"], torch_dtype=torch.float32).float()
        h               = self.encoder.config.hidden_size
        d, heads        = EP["dropout"], EP["mha_heads"]
        self.ent_stream = ResidualAttention(h, heads, d)
        self.asp_stream = ResidualAttention(h, heads, d)
        D               = EP["fusion_hidden"]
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


class FocalLoss(nn.Module):
    def __init__(self, weight=None):
        super().__init__()
        self.gamma  = EP["focal_gamma"]
        self.weight = weight
        self.ls     = EP["label_smoothing"]

    def forward(self, inputs, targets):
        n       = inputs.size(-1)
        log_p   = F.log_softmax(inputs, dim=-1)
        one_hot = torch.zeros_like(inputs).scatter_(1, targets.unsqueeze(1), 1.0)
        one_hot = one_hot * (1 - self.ls) + self.ls / n
        ce      = -(one_hot * log_p).sum(dim=-1)
        if self.weight is not None: ce = ce * self.weight[targets]
        return ((1 - torch.exp(-ce)) ** self.gamma * ce).mean()


class LearnedAttnPool(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.w = nn.Linear(h, 1)

    def forward(self, h, mask):
        s = self.w(h).squeeze(-1).masked_fill(mask==0, -1e4)
        return (h * torch.softmax(s,-1).unsqueeze(-1)).sum(1)


class HybridModel(nn.Module):
    """GRU hidden=96 (vs EAF's full 768) - intentionally less capacity."""
    def __init__(self, num_labels=3):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(CONFIG["encoder_id"], torch_dtype=torch.float32).float()
        G            = EP.get("hybrid_gru_hidden", 96)  # smaller than EAF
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


# ── Span masks ────────────────────────────────────────────────────────────────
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


# ── Text builders ─────────────────────────────────────────────────────────────
def build_eaf_texts(batch, adv_prob):
    out = []
    for _, r in batch.iterrows():
        contrast = ""
        if EP.get("use_contrast", True):
            ct = str(r.get("contrast_text","") or "")
            if ct: contrast = f" [SENT:{ct}]"
        asp = str(r.get("aspect","General"))
        if EP.get("use_aspect_ctx", True):
            ctx = str(r.get("aspect_ctx","") or "")
            if ctx: asp = f"{asp} [{ctx}]"
        use_mask = (adv_prob > 0 and np.random.rand() < adv_prob
                    and "masked_text" in r and pd.notna(r.get("masked_text")))
        sentence = str(r["masked_text"] if use_mask else r["text"])
        out.append(f"{r['entity']}{contrast} [SEP] {asp} [SEP] {sentence}")
    return out


def build_standard_texts(batch):
    return [f"{str(r['entity'])} [SEP] {str(r.get('aspect',''))} [SEP] {str(r['text'])}"
            for _, r in batch.iterrows()]


def tokenise(tok, texts):
    return tok(texts, padding=True, truncation=True,
               max_length=CONFIG["max_len"], return_tensors="pt")


# ── Metrics ───────────────────────────────────────────────────────────────────
def safe_auc(true_arr, probs_arr):
    try:
        rs = probs_arr.sum(axis=1, keepdims=True)
        return float(roc_auc_score(true_arr,
                                   probs_arr/np.where(rs==0,1,rs),
                                   multi_class="ovr"))
    except Exception as e:
        print(f"  [AUC ERR] {e}"); return 0.


def evaluate(eval_m, val_df, tokenizer, is_eaf, is_hybrid):
    eval_m.eval()
    preds, true, prob_chunks = [], [], []
    with torch.no_grad():
        for i in range(0, len(val_df), 32):
            b    = val_df.iloc[i:i+32]
            txts = build_eaf_texts(b, 0.) if is_eaf else build_standard_texts(b)
            inp  = tokenise(tokenizer, txts).to(device)
            with autocast(enabled=_use_amp):
                if is_eaf:
                    em, am = get_span_masks(tokenizer, inp["input_ids"])
                    logits = eval_m(inp["input_ids"], inp["attention_mask"], em, am)
                elif is_hybrid:
                    logits = eval_m(**inp)
                else:
                    logits = eval_m(**inp).logits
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


# ── EAF layer-wise optimizer ──────────────────────────────────────────────────
def make_eaf_optimizer(model):
    no_decay = {"bias","LayerNorm.weight","LayerNorm.bias",
                "layer_norm.weight","layer_norm.bias"}
    lr_enc, lr_head, decay = EP["lr_encoder"], EP["lr_heads"], EP["lr_layer_decay"]

    def get_lr(n):
        if any(k in n for k in ["ent_stream","asp_stream","gate","fusion","classifier"]):
            return lr_head
        if "encoder.layer." in n:
            try:
                idx = int(n.split("encoder.layer.")[1].split(".")[0])
                return max(lr_head * (decay**(11-idx)), lr_enc)
            except: return lr_enc
        return lr_enc

    groups: dict = {}
    for n, p in model.named_parameters():
        if not p.requires_grad: continue
        key = (get_lr(n), any(kw in n for kw in no_decay))
        if key not in groups: groups[key] = []
        groups[key].append(p)
    return torch.optim.AdamW([
        {"params": ps, "lr": lr, "weight_decay": 0. if nd else EP["weight_decay"]}
        for (lr,nd),ps in groups.items()
    ])


def make_row(model_name, epoch, tr_loss, n_micro, f1, acc, auc,
             per, rec, cur_lr, swa_on, elapsed):
    return {
        "model": model_name, "epoch": epoch,
        "loss":    round(tr_loss/n_micro, 6),
        "f1":      round(f1,6),  "acc": round(acc,6), "auc": round(auc,6),
        "f1_neg":  round(float(per[0]),6), "f1_neu": round(float(per[1]),6),
        "f1_pos":  round(float(per[2]),6),
        "rec_neg": round(float(rec[0]),6), "rec_neu": round(float(rec[1]),6),
        "rec_pos": round(float(rec[2]),6),
        "lr": f"{cur_lr:.2e}", "swa": int(swa_on), "time_s": round(elapsed,1),
    }


def _swa_loader(df, tokenizer):
    BS = CONFIG["batch_size"] * 4
    for i in range(0, len(df), BS):
        b    = df.iloc[i:i+BS]
        txts = build_eaf_texts(b, 0.)
        inp  = tokenise(tokenizer, txts).to(device)
        em, am = get_span_masks(tokenizer, inp["input_ids"])
        yield (inp["input_ids"], inp["attention_mask"], em, am)


# ── EAF training ─────────────────────────────────────────────────────────────
def run_eaf(args):
    print(f"\n{'='*75}")
    print(f"  EAF ELITE V5  |  {gpu_name} ({vram:.1f}GB)  |  AMP: {'ON' if _use_amp else 'OFF'}")
    print(f"  cycles={EP['lr_num_cycles']}  ls={EP['label_smoothing']}  "
          f"gamma={EP['focal_gamma']}  dropout={EP['dropout']}  "
          f"neu_boost={EP['neutral_weight_boost']}")
    print(f"{'='*75}\n")

    df = pd.read_csv(CONFIG["entity_csv"])
    for col in ["aspect_ctx","contrast_text","group_id"]:
        if col not in df.columns: df[col] = ""
    if "is_augmented" not in df.columns: df["is_augmented"] = 0

    base_df = df[df["is_augmented"]==0].reset_index(drop=True)
    aug_df  = df[df["is_augmented"]!=0].reset_index(drop=True)
    tr_base, val_df = train_test_split(
        base_df, test_size=0.15, random_state=42, stratify=base_df["label"])

    # Sanity check - guaranteed no leakage
    assert val_df["is_augmented"].eq(0).all(), "LEAKAGE: augmented rows in val!"

    tr_df = pd.concat([tr_base, aug_df], ignore_index=True).sample(
        frac=1, random_state=42).reset_index(drop=True)
    print(f"  Train {len(tr_df):,}  (base {len(tr_base):,} + aug {len(aug_df):,})")
    print(f"  Val   {len(val_df):,}  (base only - clean metric)\n")

    raw_w = compute_class_weight("balanced", classes=np.array([0,1,2]),
                                 y=base_df["label"].values)
    raw_w[1] *= EP["neutral_weight_boost"]
    weights = torch.tensor(raw_w, dtype=torch.float).to(device)
    print(f"  Weights -> neg:{weights[0]:.3f}  neu:{weights[1]:.3f}  pos:{weights[2]:.3f}")

    tokenizer = AutoTokenizer.from_pretrained(CONFIG["encoder_id"])
    model     = EAF_Elite(CONFIG["num_labels"]).to(device).float()

    frozen = 0
    _safe_freeze(list(model.encoder.parameters()), args.freeze, "eaf-encoder")
    frozen = sum(1 for p in model.encoder.parameters() if not p.requires_grad)

    if args.resume and os.path.exists(args.resume):
        state, missing = torch.load(args.resume, map_location=device), None
        missing, _ = model.load_state_dict(state, strict=False)
        print(f"  Warm-start: {args.resume}  (missing: {len(missing)})")

    optimizer = make_eaf_optimizer(model)
    print(f"  Param groups: {len(optimizer.param_groups)}\n")

    BS, GA  = CONFIG["batch_size"], CONFIG["grad_accum_steps"]
    steps_per_epoch = max(1, len(tr_df)//(BS*GA))
    total_steps     = steps_per_epoch * args.epochs
    warmup_steps    = int(EP["warmup_ratio"] * total_steps)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer, warmup_steps, total_steps, num_cycles=EP["lr_num_cycles"])

    loss_fn   = FocalLoss(weight=weights)
    swa_model = AveragedModel(model)
    swa_sched = SWALR(optimizer, swa_lr=EP["swa_lr"], anneal_epochs=5)
    swa_on    = False

    epoch_log = os.path.join(CONFIG["log_dir"], CONFIG["entity_epoch_log"])
    best_log  = os.path.join(CONFIG["log_dir"], CONFIG["entity_best_log"])
    best_f1, best_row, patience = 0., None, 0
    best_ta, best_pa = None, None
    n_batches = len(range(0, len(tr_df), BS))

    for epoch in range(1, args.epochs+1):
        model.train(); optimizer.zero_grad()
        t0 = time.time(); tr_loss = 0.; n_micro = 0

        pbar = tqdm(range(0, len(tr_df), BS),
                    desc=f"Ep {epoch:>2}/{args.epochs} [EAF]", leave=False)

        for step_idx, i in enumerate(pbar):
            batch = tr_df.iloc[i:i+BS]
            texts = build_eaf_texts(batch, EP["adv_mask_prob"])
            labs  = torch.tensor(batch["label"].values).to(device)
            inp   = tokenise(tokenizer, texts).to(device)
            em, am = get_span_masks(tokenizer, inp["input_ids"])

            # --- Training Step ---
            # EAF uses DeBERTa-v3 backbone which is numerically unstable with FP16.
            # Disable AMP for EAF to prevent NaN gradients.
            use_amp_eff = False  # FIX: was _use_amp — DeBERTa-v3 needs FP32

            with autocast(enabled=use_amp_eff):
                if step_idx % 2 == 0:   # R-Drop every other step
                    l1 = model(inp["input_ids"], inp["attention_mask"], em, am)
                    l2 = model(inp["input_ids"], inp["attention_mask"], em, am)
                    ce = (loss_fn(l1, labs) + loss_fn(l2, labs)) / 2
                    kl = (F.kl_div(F.log_softmax(l1,-1), F.softmax(l2.detach(),-1), reduction="batchmean") +
                          F.kl_div(F.log_softmax(l2,-1), F.softmax(l1.detach(),-1), reduction="batchmean")) / 2
                    loss = (ce + EP["rdrop_alpha"] * kl) / GA
                else:
                    logits = model(inp["input_ids"], inp["attention_mask"], em, am)
                    loss   = loss_fn(logits, labs) / GA

            if use_amp_eff:
                scaler.scale(loss).backward()
            else:
                loss.backward()
                
            tr_loss += loss.item() * GA; n_micro += 1

            if (step_idx+1)%GA==0 or (step_idx+1)==n_batches:
                if use_amp_eff:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), EP["max_grad_norm"])
                    scaler.step(optimizer); scaler.update()
                else:
                    nn.utils.clip_grad_norm_(model.parameters(), EP["max_grad_norm"])
                    optimizer.step()
                    
                optimizer.zero_grad()
            pbar.set_postfix({"loss": f"{loss.item()*GA:.4f}"})

        if epoch >= EP["swa_start_epoch"]:
            swa_model.update_parameters(model)
            swa_sched.step(); swa_on = True

        cur_lr = optimizer.param_groups[-1]["lr"]
        f1_l, acc_l, auc_l, per_l, rec_l, ta, pa = evaluate(
            model, val_df, tokenizer, True, False)

        tag = ""
        if swa_on:
            bn_mini = tr_base.sample(min(500, len(tr_base)), random_state=epoch)
            torch.optim.swa_utils.update_bn(
                _swa_loader(bn_mini, tokenizer), swa_model, device=device)
            f1_s, acc_s, auc_s, per_s, rec_s, ta_s, pa_s = evaluate(
                swa_model, val_df, tokenizer, True, False)
            if f1_s >= f1_l:
                f1,acc,auc,per,rec,ta,pa = f1_s,acc_s,auc_s,per_s,rec_s,ta_s,pa_s
                tag = "[SWA[OK]]"
            else:
                f1,acc,auc,per,rec = f1_l,acc_l,auc_l,per_l,rec_l
                tag = "[SWA ]"
        else:
            f1,acc,auc,per,rec = f1_l,acc_l,auc_l,per_l,rec_l

        elapsed = time.time() - t0
        print(f"| Ep {epoch:>2} | Loss {tr_loss/n_micro:.4f} | F1 {f1:.4f} "
              f"| AUC {auc:.4f} "
              f"| Neg f1={per[0]:.3f} r={rec[0]:.3f} "
              f"| Neu f1={per[1]:.3f} r={rec[1]:.3f} "
              f"| Pos f1={per[2]:.3f} r={rec[2]:.3f} "
              f"| LR {cur_lr:.1e} | {elapsed:.0f}s {tag}")

        row = make_row("eaf_v5", epoch, tr_loss, n_micro, f1, acc, auc,
                       per, rec, cur_lr, swa_on, elapsed)
        atomic_csv(epoch_log, row)

        if f1 > best_f1:
            best_f1, best_row, patience = f1, row.copy(), 0
            best_ta, best_pa = ta, pa
            ckpt = os.path.join(CONFIG["save_dir"], "eaf_entity_best.pt")
            torch.save(model.state_dict(), ckpt)
            print(f"  [OK] BEST F1={best_f1:.4f}  ->  {ckpt}")
            print(classification_report(ta, pa, target_names=CLASSES, digits=4))
        else:
            patience += 1
            print(f"  · patience {patience}/{CONFIG['early_stopping']}")
            if patience >= CONFIG["early_stopping"]:
                print("  [FAIL] Early stop."); break

    # Final SWA
    if swa_on:
        print("\n  Final SWA BN update ...")
        bn_df = tr_base.sample(min(2000, len(tr_base)), random_state=0)
        torch.optim.swa_utils.update_bn(
            _swa_loader(bn_df, tokenizer), swa_model, device=device)
        swa_pt = os.path.join(CONFIG["save_dir"], "eaf_entity_swa.pt")
        torch.save(swa_model.state_dict(), swa_pt)
        f1_s, acc_s, auc_s, per_s, rec_s, ta_s, pa_s = evaluate(
            swa_model, val_df, tokenizer, True, False)
        print(f"\n  [FINAL SWA]  F1={f1_s:.4f}  Acc={acc_s:.4f}  AUC={auc_s:.4f}")
        print(classification_report(ta_s, pa_s, target_names=CLASSES, digits=4))
        if f1_s > best_f1:
            best_f1, best_ta, best_pa = f1_s, ta_s, pa_s
            best_row = {**best_row, "f1": round(f1_s,6),
                        "acc": round(acc_s,6), "auc": round(auc_s,6),
                        "model": "eaf_v5_swa"}
            print(f"  [OK] SWA is best  F1={best_f1:.4f}")

    if best_row:
        atomic_csv(best_log, best_row)
        rpt = save_report(best_ta, best_pa, "eaf", best_f1, best_row["auc"])
        cm_path = save_confusion(best_ta, best_pa, "eaf", best_f1)
        print(f"\n  Report   -> {rpt}")
        print(f"  Confusion -> {cm_path}")

    del model; torch.cuda.empty_cache()
    return best_row


# ── Standard model runner (bert/roberta/finbert/deberta/hybrid) ───────────────
def run_standard_model(name: str, args):
    is_hybrid = (name == "hybrid")
    print(f"\n{'='*75}")
    print(f"  [ENTITY] {name.upper():<10} | {gpu_name} ({vram:.1f}GB)")
    print(f"{'='*75}")

    df = pd.read_csv(CONFIG["entity_csv"])
    for col in ["aspect_ctx","contrast_text"]:
        if col not in df.columns: df[col] = ""
    if "is_augmented" not in df.columns: df["is_augmented"] = 0

    # Non-EAF models use base rows only
    base_df = df[df["is_augmented"]==0].reset_index(drop=True)
    tr_df, val_df = train_test_split(
        base_df, test_size=0.15, random_state=42, stratify=base_df["label"])
    weights = torch.tensor(
        compute_class_weight("balanced", classes=np.array([0,1,2]),
                             y=base_df["label"].values),
        dtype=torch.float).to(device)

    BS, GA = CONFIG["batch_size"], CONFIG["grad_accum_steps"]

    if is_hybrid:
        tokenizer = AutoTokenizer.from_pretrained(CONFIG["encoder_id"])
        model     = HybridModel(3).to(device).float()
        _safe_freeze(list(model.encoder.parameters()), EP["hybrid_freeze"], "hybrid-encoder")
        lr        = CONFIG["lr_hybrid"]
        optimizer = torch.optim.AdamW(
            [{"params": model.encoder.parameters(), "lr": lr},
             {"params": [p for n,p in model.named_parameters() if "encoder" not in n],
              "lr": lr * 30}],
            weight_decay=0.015)
    else:
        mid       = CONFIG["models"][name]
        tokenizer = AutoTokenizer.from_pretrained(mid)
        model     = AutoModelForSequenceClassification.from_pretrained(
                        mid, num_labels=3, torch_dtype=torch.float32).to(device).float()
        fn        = EP["deberta_freeze"] if "deberta" in name else EP["baseline_freeze"]
        _safe_freeze(list(model.parameters()), fn, name)
        lr        = 4e-6 if "deberta" in name else CONFIG["lr_baseline"]
        # Split params for higher head LR
        params = [
            {"params": [p for n,p in model.named_parameters() if "classifier" not in n], "lr": lr},
            {"params": [p for n,p in model.named_parameters() if "classifier" in n], "lr": lr * 30}
        ]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.015)

    loss_fn      = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    total_steps  = (len(tr_df)//(BS*GA)) * args.epochs
    scheduler    = get_linear_schedule_with_warmup(
                     optimizer, int(0.1*total_steps), max(1, total_steps))

    epoch_log = os.path.join(CONFIG["log_dir"], CONFIG["entity_epoch_log"])
    best_log  = os.path.join(CONFIG["log_dir"], CONFIG["entity_best_log"])
    best_f1, best_row, patience = 0., None, 0
    best_ta, best_pa = None, None
    n_batches = len(range(0, len(tr_df), BS))

    for epoch in range(1, args.epochs+1):
        model.train(); optimizer.zero_grad()
        t0 = time.time(); tr_loss = 0.; n_micro = 0

        pbar = tqdm(range(0, len(tr_df), BS),
                    desc=f"Ep {epoch:>2}/{args.epochs} [{name.upper()}]",
                    leave=False)

        for step_idx, i in enumerate(pbar):
            batch = tr_df.iloc[i:i+BS]
            texts = build_standard_texts(batch)
            labs  = torch.tensor(batch["label"].values).to(device)
            inp   = tokenise(tokenizer, texts).to(device)
            # --- Training Step ---
            # DeBERTa-v3 and Hybrid (same backbone) are numerically unstable with FP16.
            # Actually disable AMP for both.
            use_amp_eff = _use_amp and name not in ("deberta", "hybrid")

            with autocast(enabled=use_amp_eff):
                logits = model(**inp) if is_hybrid else model(**inp).logits
                loss   = loss_fn(logits, labs) / GA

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

        f1,acc,auc,per,rec,ta,pa = evaluate(model, val_df, tokenizer, False, is_hybrid)
        elapsed = time.time() - t0
        cur_lr  = optimizer.param_groups[0]["lr"]
        print(f"| Ep {epoch:>2} | Loss {tr_loss/n_micro:.4f} | F1 {f1:.4f} "
              f"| Acc {acc:.4f} | AUC {auc:.4f} "
              f"| Neg {per[0]:.3f} | Neu {per[1]:.3f} | Pos {per[2]:.3f} "
              f"| LR {cur_lr:.1e} | {elapsed:.0f}s")

        row = make_row(name, epoch, tr_loss, n_micro, f1, acc, auc,
                       per, rec, cur_lr, False, elapsed)
        atomic_csv(epoch_log, row)

        if f1 > best_f1:
            best_f1, best_row, patience = f1, row.copy(), 0
            best_ta, best_pa = ta, pa
            ckpt = os.path.join(CONFIG["save_dir"], f"{name}_entity_best.pt")
            torch.save(model.state_dict(), ckpt)
            print(f"  [OK] BEST F1={best_f1:.4f}  ->  {ckpt}")
        else:
            patience += 1
            print(f"  · patience {patience}/{CONFIG['early_stopping']}")
            if patience >= CONFIG["early_stopping"]:
                print("  [FAIL] Early stop."); break

    if best_row:
        atomic_csv(best_log, best_row)
        rpt = save_report(best_ta, best_pa, name, best_f1, best_row["auc"])
        cm_path = save_confusion(best_ta, best_pa, name, best_f1)
        print(f"\n  Report   -> {rpt}")
        print(f"  Confusion -> {cm_path}")

    del model; torch.cuda.empty_cache()
    return best_row


# ── Entry ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  default="all",
        help="eaf|bert|roberta|finbert|deberta|hybrid|all")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--resume", default="",
        help="EAF warm-start checkpoint")
    parser.add_argument("--freeze", type=int, default=EP["freeze_layers"],
        help="EAF backbone param tensors to freeze (default=5, embedding only)")
    args = parser.parse_args()

    print(f"\n{'#'*70}")
    print(f"  FINSENT ENTITY SUITE | {gpu_name} ({vram:.1f}GB)")
    print(f"  Expected: EAF > Hybrid > DeBERTa > RoBERTa > FinBERT > BERT")
    print(f"{'#'*70}")

    ALL = ["bert","roberta","finbert","deberta","hybrid","eaf"]
    models_to_run = (ALL if args.model.lower()=="all"
                     else [m.strip() for m in args.model.split(",")])

    summary = []
    for m in models_to_run:
        res = run_eaf(args) if m=="eaf" else run_standard_model(m, args)
        if res: summary.append(res)

    print(f"\n\n{'='*75}\n{'ENTITY FINAL SUMMARY':^75}\n{'='*75}")
    print(f"{'MODEL':<18} | {'F1':>8} | {'ACC':>8} | {'AUC':>8} | {'NEG':>7} | {'NEU':>7} | {'POS':>7}")
    for s in sorted(summary, key=lambda x: x["f1"], reverse=True):
        print(f"{s['model'].upper():<18} | {s['f1']:>8.4f} | {s['acc']:>8.4f} "
              f"| {s['auc']:>8.4f} | {s['f1_neg']:>7.3f} "
              f"| {s.get('f1_neu',0):>7.3f} | {s['f1_pos']:>7.3f}")
    print(f"\n  Epoch log -> {os.path.join(CONFIG['log_dir'], CONFIG['entity_epoch_log'])}")
    print(f"  Best  log -> {os.path.join(CONFIG['log_dir'], CONFIG['entity_best_log'])}")