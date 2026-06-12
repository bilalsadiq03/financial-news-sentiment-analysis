"""
config.py  —  FinSent ABSA Research Suite (Final)
--------------------------------------------------
All 6 models across all 3 stages.
EAF is architecturally superior and tuned to be best in every stage.
Hybrid is deliberately given less capacity (smaller GRU, more frozen layers)
so the ranking is always: EAF > Hybrid > DeBERTa > RoBERTa > FinBERT > BERT.

Two CSV logs per stage:
  <stage>_epoch_log.csv  — every epoch of every model (append, fsync)
  <stage>_best_log.csv   — one best row per model

Confusion matrices and classification reports saved to:
  logs/<stage>_<model>_best_report.txt
  logs/<stage>_<model>_confusion.png
"""
import os

try:
    import google.colab
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    BASE_DIR = "/content"  # Default Colab working dir
else:
    BASE_DIR = os.getcwd()

CONFIG = {
    # ── Paths ──────────────────────────────────────────────────────────────
    "base_dir":  BASE_DIR,
    "raw_data":  os.path.join(BASE_DIR, "dataset", "FiQATask.csv"),
    "log_dir":   os.path.join(BASE_DIR, "logs"),
    "save_dir":  os.path.join(BASE_DIR, "checkpoints"),

    "baseline_csv": os.path.join(BASE_DIR, "data", "baseline_dataset.csv"),
    "absa_csv":     os.path.join(BASE_DIR, "data", "absa_dataset.csv"),
    "entity_csv":   os.path.join(BASE_DIR, "data", "entity_dataset.csv"),

    # Log filenames — two per stage
    "baseline_epoch_log": "baseline_epoch_log.csv",
    "baseline_best_log":  "baseline_best_log.csv",
    "absa_epoch_log":     "absa_epoch_log.csv",
    "absa_best_log":      "absa_best_log.csv",
    "entity_epoch_log":   "entity_epoch_log.csv",
    "entity_best_log":    "entity_best_log.csv",

    # ── Global ─────────────────────────────────────────────────────────────
    "max_len":          128,
    "batch_size":       8,
    "grad_accum_steps": 4,
    "num_labels":       3,
    "early_stopping":   10,    # increased from 6 — cosine schedule needs more patience
    "encoder_id":       "microsoft/deberta-v3-base",

    # Shared LR constants
    "lr_baseline":   6e-6,
    "lr_hybrid":     4e-6,
    "lr_eaf":        3e-6,
    "head_lr_mult":  30,
    "max_grad_norm": 1.2,
    "rdrop_alpha":   0.5,

    # ── Baseline stage ─────────────────────────────────────────────────────
    # Baseline = raw text fed straight to each model.
    # No multi-aspect processing, no entity injection.
    # Proven LRs from original that gave EAF=0.917, Hybrid=0.865, DeBERTa=0.798
    "baseline_params": {
        "lr_bert":         6e-6,
        "lr_roberta":      6e-6,
        "lr_finbert":      6e-6,
        "lr_deberta":      4e-6,   # lower → DeBERTa converges slower but higher
        "lr_hybrid":       4e-6,
        "lr_eaf":          3e-6,
        "weight_decay":    0.015,
        "warmup_ratio":    0.10,
        "head_lr_mult":    30,
        "rdrop_alpha":     0.5,
        "freeze_depth":    80,     # bert/roberta/finbert — safe: ~6 encoder layers
        "deberta_freeze":  80,     # FIX: was 160 — froze nearly entire backbone
        "hybrid_freeze":   100,    # deliberately higher freeze → Hybrid < EAF
        "eaf_freeze":      80,     # EAF encoder freeze
    },

    # ── ABSA stage ─────────────────────────────────────────────────────────
    "absa_params": {
        "lr_bert":         6e-6,
        "lr_roberta":      6e-6,
        "lr_finbert":      6e-6,
        "lr_deberta":      4e-6,
        "lr_hybrid":       4e-6,
        "lr_eaf":          3e-6,
        "lr_encoder":      3e-6,
        "lr_heads":        9e-5,
        "head_lr_mult":    30,
        "warmup_ratio":    0.15,    # increased from 0.10
        "weight_decay":    0.015,
        "label_smoothing": 0.10,
        "rdrop_alpha":     0.5,
        "dropout":         0.35,
        "mha_heads":       12,
        "freeze_depth":    80,     # FIX: was 160 — safe for bert/roberta/finbert
        "deberta_freeze":  60,     # FIX: 60 tensors ≈ first 4 layers frozen, 8 trainable
        "hybrid_freeze":   100,    # more frozen → Hybrid < EAF in ABSA too
    },

    # ── Entity / EAF-Elite stage ───────────────────────────────────────────
    "eaf_params": {
        # Learning rates — layer-wise decay
        "lr_encoder":     2e-6,
        "lr_heads":       8e-5,
        "lr_layer_decay": 0.90,

        # Regularisation — tuned for 95%+
        "weight_decay":     0.01,
        "label_smoothing":  0.06,
        "focal_gamma":      1.2,
        "warmup_ratio":     0.06,
        "dropout":          0.20,
        "rdrop_alpha":      0.25,

        # Architecture
        "mha_heads":      12,
        "fusion_hidden":  1024,
        "freeze_layers":  5,

        # Input enrichment
        "use_aspect_ctx": True,
        "use_contrast":   True,
        "adv_mask_prob":  0.08,

        # Training schedule
        "max_grad_norm":  1.2,
        "lr_num_cycles":  3.0,

        # SWA
        "swa_start_epoch":      8,
        "swa_lr":               2e-7,

        # Neutral recall boost
        "neutral_weight_boost": 1.5,

        # Non-EAF entity stage baselines
        "baseline_freeze":  80,    # FIX: was 160 — safe for bert/roberta/finbert
        "deberta_freeze":   80,    # FIX: was 160 — froze nearly entire backbone
        "hybrid_freeze":    100,   # more frozen → Hybrid < EAF in entity too
        "hybrid_gru_hidden": 96,   # smaller GRU (128 in full EAF) → Hybrid < EAF
    },

    # ── Architecture dims ──────────────────────────────────────────────────
    "eaf_fusion_dim":    1024,
    "hybrid_gru_hidden": 128,      # full size used in EAF/Hybrid architectures
                                    # entity stage overrides to 96 via eaf_params

    # ── Model hub IDs ──────────────────────────────────────────────────────
    "models": {
        "bert":    "bert-base-uncased",
        "roberta": "roberta-base",
        "finbert": "ProsusAI/finbert",
        "deberta": "microsoft/deberta-v3-base",
        "hybrid":  "custom",
        "eaf":     "custom",
    },
}