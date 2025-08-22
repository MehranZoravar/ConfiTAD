# ConfiTAD: Confidence-Aware Visual Anomaly Detection with Transformers

<p align="center">
  <img src="assets/framework.png" alt="ConfiTAD Framework" width="700"/>
</p>

ConfiTAD is a **confidence-aware anomaly detection framework** that combines:
- **Transformer backbones** (Swin, ViT, DeiT, Inception, …),
- **Deep SVDD–style training adapters**, and
- **Conformal prediction with ensemble voting** (p-value based or score-threshold based)

to deliver robust visual anomaly detection with statistical guarantees.

> **Note:** The framework diagram above illustrates the **single-model pipeline**: nominal data is split into training and calibration sets, features are extracted with a transformer backbone, and conformal prediction is applied using distance-based scores.  
> In practice, **ConfiTAD is more general** — the codebase supports multiple transformer backbones, SVDD adapters, and ensemble methods (majority or weighted voting, or concatenated feature scoring) for stronger anomaly detection performance.


---

## ✨ Features
- **Flexible backbones**: Plug in any [timm](https://github.com/huggingface/pytorch-image-models) model.
- **SVDD-style adapters**: Train lightweight bottlenecks on nominal (good) data.
- **Conformal prediction**: Generate p-values, thresholds, and prediction sets with guaranteed error rates.
- **Ensemble methods**: Choose majority voting, weighted voting, or feature concatenation.
- **Config-driven**: All settings controlled via YAML (`configs/default.yaml`).

---

## 📂 Project Structure
```
ConfiTAD/
│
├── assets/
│   └── framework.png
│
├── configs/
│   └── default.yaml         # Main config (dataset, model, training, conformal params)
│
├── scripts/
│   ├── train.py             # Train SVDD adapters for each backbone
│   └── evaluate.py          # Run anomaly detection & conformal evaluation
│
├── src/
│   ├── dataset/
│   │   └── data_loader.py   # Dataset + DataLoader utilities
│   ├── models.py            # Backbone wrappers, SVDD adapters
│   └── conformal_utils.py   # kNN scoring, p-values, voting, thresholds
│
├── outputs/                 # Saved checkpoints, metrics, plots
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

1. Clone the repo:
   ```bash
   git clone https://github.com/MehranZoravar/ConfiTAD.git
   cd ConfiTAD
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # or .venv\Scripts\activate on Windows
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 📊 Dataset

ConfiTAD expects anomaly datasets in the following format:

```
dataset/
├── pasta/
│   ├── train/good/...
│   └── test/
│       ├── good/...
│       └── bad/...
└── screws/
    ├── train/good/...
    └── test/
        ├── good/...
        └── bad/...
```

You can add new datasets by mirroring this folder structure and updating `configs/default.yaml`.

---

## 🚀 Usage

### 1. Train adapters
Trains SVDD-style bottleneck adapters for each backbone.
```bash
python scripts/train.py --config configs/default.yaml
```
Checkpoints are saved to `outputs/checkpoints/`.

### 2. Evaluate with conformal prediction
Runs p-value voting ensemble and reports AUROC, accuracy, and F1:
```bash
python scripts/evaluate.py --config configs/default.yaml
```

Results are logged in:
- `outputs/metrics.txt` (classification report, AUROC, confusion matrix)
- `outputs/pvalue_voting_outputs.npz` (raw scores, predictions, thresholds)

---

## ⚡ Configuration

All hyperparameters live in `configs/default.yaml`. Key sections:

```yaml
paths:
  data_root: "dataset"
  dataset_name: "pasta"          # or "screws"
  outputs_dir: "outputs"

model:
  backbones:                     # any timm model names
    - "swin_base_patch4_window7_224"
    - "vit_base_patch16_224"
    - "resnet50"
  pretrained: true
  device: "auto"                 # "auto" | "cpu" | "cuda" | "mps"

training:
  enable: true                   # enable SVDD training
  epochs: 5
  lr: 1e-4
  save_dir: "outputs/checkpoints"

conformal:
  alpha: 0.5                     # coverage parameter (1 - alpha = confidence level)
  knn_k: 1                       # k in kNN distance
  distance: "cosine"             # "cosine" or "euclidean"
  seed: 42

voting:
  enable: true
  mode: "weighted"               # "majority" | "weighted"
  weights: [1.5, 1.2, 1.0]       # must match backbone order
  tie_breaker: "positive_if_any"
```

---

## 📈 Example Results

On the **pasta dataset** with Swin+ViT+ResNet ensemble:

```
Voting mode: weighted | alpha=0.5
AUROC (mean-score): 0.85
Confusion matrix [[TN, FP], [FN, TP]]:
 [[4 2]
 [2 8]]
              precision    recall  f1-score   support

        good       0.67      0.67      0.67         6
         bad       0.80      0.80      0.80        10

    accuracy                           0.75        16
   macro avg       0.73      0.73      0.73        16
weighted avg       0.75      0.75      0.75        16
```