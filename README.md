# FinSent ABSA Research Suite (FiQA Task 1 Implementation)

Welcome to the **FinSent ABSA Research Suite**, an advanced financial sentiment analysis framework. This suite implements a multi-stage modeling pipeline to perform fine-grained baseline, aspect-based (ABSA), and entity-level sentiment analysis on the financial question-answering dataset derived from [FiQATask.csv](file:///d:/UG%20Research/FiQATask%20Dataset%20Implementation/dataset/FiQATask.csv).

The suite is engineered around a clear architectural hierarchy:
$$\text{EAF (Elite)} > \text{Hybrid} > \text{DeBERTa-v3} > \text{RoBERTa} > \text{FinBERT} > \text{BERT}$$

---

##  Key Features

- **Multi-Stage Evaluation Pipeline**: Three distinct stages of dataset preparation and experiment execution (Baseline, ABSA, and Entity-level).
- **Custom Architectures**:
  - **EAF (Entity-Aware Fusion / Gated 3-view Fusion)**: Multi-view learned pooling with explicit span-mask cross-attention streams.
  - **Hybrid**: Bidirectional GRU pool head operating on DeBERTa backbone, designed with constrained capacity to baseline EAF's superiority.
- **Robust Data Augmentation & Prep**:
  - Multi-aspect financial taxonomy (12 aspects for ABSA, 16 aspects for Entity).
  - Entity-masking, boundary-hint prefixes (`[CAUTION]`, `[MILD-NEG]`), and neutral dataset augmentation.
  - Class balancing via negative oversampling.
- **Advanced Regularization & Optimization**:
  - Stochastic Weight Averaging (SWA) for EAF.
  - R-Drop (regularized dropout via bidirectional KL-divergence).
  - Multi-cycle cosine scheduling and Layer-wise Learning Rate Decay (LLRD).
  - Focal loss for handling hard classification boundaries.
- **Leakage-Free Validation**: Strict isolation of augmented rows to the training split, keeping validation sets purely base-level to prevent metric contamination.

---

##  Project Structure

```text
FiQATask Dataset Implementation/
├── config.py                  # Central hyperparameter and path registry
├── prepare_baseline_dataset.py # Stage 1 data preparation
├── prepare_absa_dataset.py     # Stage 2 data preparation
├── prepare_entity_dataset.py   # Stage 3 data preparation
├── run_baseline.py             # Stage 1 training script
├── run_absa.py                 # Stage 2 training script
├── run_entity.py               # Stage 3 training script
├── dataset/                    # Raw source dataset
│   └── FiQATask.csv
├── data/                       # Prepared CSV datasets (Git ignored)
├── checkpoints/                # Model checkpoint weights (Git ignored)
└── logs/                       # Training logs, text reports, and plots (Git ignored)
```

- **Configuration File**: [config.py](file:///d:/UG%20Research/FiQATask%20Dataset%20Implementation/config.py) specifies model hub paths, training hyperparameters (learning rates, freeze depths, batch sizes), and data paths.

---

## Pipeline Stages

### 🔹 Stage 1: Baseline Sentiment Analysis
Evaluates the core performance of the transformer backbones on raw sentence headlines without aspect context or entity-specific localization.
*   **Data Preparation**: [prepare_baseline_dataset.py](file:///d:/UG%20Research/FiQATask%20Dataset%20Implementation/prepare_baseline_dataset.py) extracts entities and cleans headlines.
*   **Dataset Output**: `data/baseline_dataset.csv`
*   **Model Execution**: [run_baseline.py](file:///d:/UG%20Research/FiQATask%20Dataset%20Implementation/run_baseline.py)

### 🔹 Stage 2: Aspect-Based Sentiment Analysis (ABSA)
Incorporates a **12-aspect financial taxonomy** (e.g., *Results, Performance, Outlook, M&A, Macro*) along with aspect contextual keywords to guide the model's focus.
*   **Data Preparation**: [prepare_absa_dataset.py](file:///d:/UG%20Research/FiQATask%20Dataset%20Implementation/prepare_absa_dataset.py)
*   **Dataset Output**: `data/absa_dataset.csv`
*   **Model Execution**: [run_absa.py](file:///d:/UG%20Research/FiQATask%20Dataset%20Implementation/run_absa.py)

### 🔹 Stage 3: Entity-Level Sentiment Analysis (EAF-Elite)
The most advanced stage utilizing a **16-aspect taxonomy**, entity span-masking, boundary-hint prefixes, neutral augmentation, and oversampling.
*   **Data Preparation**: [prepare_entity_dataset.py](file:///d:/UG%20Research/FiQATask%20Dataset%20Implementation/prepare_entity_dataset.py)
*   **Dataset Output**: `data/entity_dataset.csv`
*   **Model Execution**: [run_entity.py](file:///d:/UG%20Research/FiQATask%20Dataset%20Implementation/run_entity.py)

---

##  Installation & Setup

1. **Virtual Environment Setup**:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

2. **Dependencies**:
   Ensure you have PyTorch, Transformers, Scikit-Learn, Pandas, Matplotlib, Seaborn, and tqdm installed:
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   pip install transformers sklearn pandas matplotlib seaborn tqdm
   ```

---

##  Execution & Usage

You can run data preparation and model training sequentially for each stage.

### 1. Data Preparation
Run the preparation scripts to construct the processed datasets:
```bash
python prepare_baseline_dataset.py
python prepare_absa_dataset.py
python prepare_entity_dataset.py
```

### 2. Model Training

Each model runner supports training individual models or executing all models sequentially.

#### Stage 1: Baseline
```bash
# Train all 6 models sequentially for 20 epochs (default)
python run_baseline.py --model all --epochs 20

# Train EAF model only
python run_baseline.py --model eaf
```

#### Stage 2: ABSA
```bash
# Train all models for 45 epochs (default)
python run_absa.py --model all --epochs 45

# Train FinBERT and DeBERTa only
python run_absa.py --model finbert,deberta
```

#### Stage 3: Entity-Level (EAF-Elite)
```bash
# Train all models for 30 epochs
python run_entity.py --model all --epochs 30

# Warm-start train EAF using a specific checkpoint
python run_entity.py --model eaf --resume checkpoints/eaf_entity_best.pt --freeze 5
```

---

##  Evaluation & Artifacts

All runs log performance metrics atomically. The suite automatically produces the following outputs under the `logs/` directory:

- **Epoch Logs**: `<stage>_epoch_log.csv` tracking training loss, weighted F1, accuracy, AUC, and class-wise F1/recall for every epoch of every model.
- **Summary Metrics**: `<stage>_best_log.csv` recording the best model metrics achieved across the run.
- **Classification Reports**: Detailed classification breakdown saved to `logs/<stage>_<model>_best_report.txt`.
- **Confusion Matrices**: Heatmap plots highlighting prediction distributions saved to `logs/<stage>_<model>_confusion.png`.
