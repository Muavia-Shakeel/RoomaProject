# Multimodal Breast Cancer Classification

A multimodal deep learning system for breast cancer classification using the **CBIS-DDSM** dataset. Combines mammography images (DenseNet201) with clinical tabular features via bidirectional cross-attention fusion.

## Results

| Metric | Value |
|--------|-------|
| Test Accuracy | **71.4%** |
| Val Accuracy | 80.8% |
| Macro F1 | ~68% |
| Dataset | CBIS-DDSM (mass cases) |
| Classes | MALIGNANT / BENIGN / BENIGN_WITHOUT_CALLBACK |

> Literature baseline for 3-class CBIS-DDSM: 55–72%. This model sits at the top of that range with no label leakage.

## Architecture

```
Mammogram Image (320×320)          Clinical Features (45-dim)
        ↓                                    ↓
  DenseNet201 backbone              FC → BN → ReLU → Dropout
  (ImageNet pretrained)             (Clinical MLP)
  → 512-dim features                → 256-dim features
        ↓                                    ↓
        └──────── Cross-Attention Fusion ────┘
                          ↓
                    Fusion MLP (256-dim)
                          ↓
               3-class Softmax Output
```

**Key design choices:**
- Layer-wise LR: backbone at `1e-5`, head at `1e-4` (prevents destroying pretrained features)
- 30-epoch image-only warmup before multimodal training
- `WarmupAwareEarlyStopping` — ignores early stop during warmup
- Weighted CrossEntropyLoss (balanced class weights)
- Clinical dropout (30%) during training to prevent over-reliance on tabular features

## Project Structure

```
RoomaProject/
├── src/
│   ├── train_with_images.py        # Main training script
│   ├── evaluate_checkpoint.py      # Checkpoint evaluation + per-class metrics
│   ├── multimodal_framework.py     # Model architecture
│   ├── clinical_preprocessor.py   # Clinical feature encoding
│   ├── xai/
│   │   └── run_xai.py             # Grad-CAM + attention + clinical importance
│   └── preprocessing/
│       ├── dicom_to_png.py        # DICOM → PNG conversion
│       └── download_data.py       # Dataset download utilities
├── data/                           # NOT in repo (168GB — download separately)
│   └── processed/csv/
│       ├── mass_train_mapped.csv   # Train set with image_path column
│       ├── mass_test_mapped.csv    # Test set with image_path column
│       ├── mass_train_encoded.csv  # 45-dim clinical features (train)
│       └── mass_test_encoded.csv  # 45-dim clinical features (test)
├── checkpoints/                    # NOT in repo (large .ckpt files)
├── results/
│   ├── diagrams/methodology.drawio # Architecture diagram
│   └── logs/                       # Training CSV logs
└── requirements.txt
```

## Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/YOUR_USERNAME/RoomaProject.git
cd RoomaProject
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Download CBIS-DDSM dataset

Download from [The Cancer Imaging Archive (TCIA)](https://www.cancerimagingarchive.net/collection/cbis-ddsm/).

Place images under `data/` and run preprocessing:

```bash
python3 src/preprocessing/dicom_to_png.py
python3 src/clinical_preprocessor.py
```

### 3. Train

```bash
python3 src/train_with_images.py
```

Training config (in `train_with_images.py`):
- `max_epochs`: 200
- `batch_size`: 12 (320×320 images)
- `lr`: 1e-4 (head), 1e-5 (backbone)
- `warmup_image_only_epochs`: 30
- `early_stop_patience`: 30

### 4. Evaluate

```bash
# Single checkpoint
python3 src/evaluate_checkpoint.py \
    --checkpoint checkpoints/multimodal_real_images/best.ckpt

# All checkpoints ranked
python3 src/evaluate_checkpoint.py \
    --checkpoint_dir checkpoints/multimodal_real_images
```

### 5. XAI Analysis

```bash
python3 src/xai/run_xai.py \
    --checkpoint checkpoints/multimodal_real_images/best.ckpt \
    --n_samples 20
```

Outputs:
- `results/xai/gradcam/` — Grad-CAM heatmaps overlaid on mammograms
- `results/xai/attention/` — Cross-attention weight charts
- `results/xai/clinical_importance.png` — Clinical feature importance (gradient-based)

## Requirements

```
torch
torchvision
pytorch-lightning
albumentations
Pillow
numpy
pandas
scikit-learn
matplotlib
```

See `requirements.txt` for pinned versions.

## Data Note

CBIS-DDSM images are **not included** in this repository due to size (168GB) and TCIA licensing. Download directly from TCIA. Clinical CSVs (`mass_train_mapped.csv`, `mass_test_mapped.csv`) are also excluded as they contain absolute local paths — regenerate using the preprocessing scripts after downloading images.

## Label Leakage Note

Earlier model runs achieved ~97.88% accuracy due to `pathology_*` one-hot columns leaking the target label into clinical features. This has been fixed — `CLINICAL_COLS` now explicitly excludes all `pathology_*` columns. The 71.4% result is the honest, leakage-free performance.

## Citation

```
@misc{cbis-ddsm,
  title   = {CBIS-DDSM: Curated Breast Imaging Subset of DDSM},
  author  = {Lee, Rebecca Sawyer and Gimenez, Francisco and Hoogi, Assaf and Rubin, Daniel},
  journal = {Scientific Data},
  year    = {2017}
}
```
