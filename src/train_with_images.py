"""
Training script using real CBIS-DDSM images.
Uses mass_train_mapped.csv + mass_test_mapped.csv.
Supports: class weights, augmentation, LR scheduling, early stopping.
"""

import sys
import logging
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint, EarlyStopping, LearningRateMonitor
)
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import albumentations as A
from albumentations.pytorch import ToTensorV2

sys.path.insert(0, str(Path(__file__).parent))
from multimodal_framework import MultimodalClassifier, create_model_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── CONFIG ────────────────────────────────────────────────────────────────────
TRAIN_CSV   = Path("data/processed/csv/mass_train_mapped.csv")
TEST_CSV    = Path("data/processed/csv/mass_test_mapped.csv")
CKPT_DIR    = Path("checkpoints/multimodal_real_images")
LOG_DIR     = Path("results/logs/multimodal_real_images")

LABEL_MAP   = {"MALIGNANT": 0, "BENIGN": 1, "BENIGN_WITHOUT_CALLBACK": 2}
IMG_SIZE    = (320, 320)

CFG = {
    "max_epochs":            200,
    "batch_size":            12,   # reduced: 320x320 images use more GPU memory
    "lr":                    1e-4,
    "weight_decay":          1e-4,
    "early_stop_patience":   30,
    "val_split":             0.15,
    "num_workers":           4,
    "image_backbone":        "densenet201",
    "clinical_input_dim":    45,
    "fusion_dim":            256,
    "num_classes":           3,
    "dropout":               0.4,
    "clinical_dropout_p":    0.3,
    "warmup_image_only_epochs": 30,
}
# ─────────────────────────────────────────────────────────────────────────────

# Clinical feature columns (48-dim one-hot from encoded CSV)
_ENCODED_CSV = Path("data/processed/csv/mass_train_encoded.csv")


def get_clinical_cols() -> list[str]:
    ref = pd.read_csv(_ENCODED_CSV, nrows=1)
    # Exclude patient_id, the raw pathology column, AND any one-hot encoded
    # pathology_* columns — these are the target label and must never be
    # fed as input features (label leakage).
    return [c for c in ref.columns
            if c != "patient_id" and not c.startswith("pathology")]


CLINICAL_COLS = get_clinical_cols()


def get_train_aug():
    return A.Compose([
        A.Rotate(limit=20, p=0.7, border_mode=0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.GaussNoise(p=0.4, std_range=(0.05, 0.15)),
        A.GaussianBlur(blur_limit=3, p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.3, p=0.5),
        A.ElasticTransform(alpha=1, sigma=50, p=0.2),
        A.Resize(*IMG_SIZE),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


def get_val_aug():
    return A.Compose([
        A.Resize(*IMG_SIZE),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


class MappedDataset(Dataset):
    """Dataset that reads image_path directly from mapped CSV."""

    def __init__(self, df: pd.DataFrame, encoded_df: pd.DataFrame,
                 transform=None, augment=None, is_train: bool = False):
        self.df = df.reset_index(drop=True)
        self.encoded = encoded_df.set_index("patient_id")
        self.transform = transform
        self.augment = augment
        self.is_train = is_train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        pid = row["patient_id"]

        # ── Image ──────────────────────────────────────────────────────────
        img_path = Path(row["image_path"])
        img = Image.open(img_path).convert("RGB")
        img_np = np.array(img)

        if self.augment:
            img_tensor = self.augment(image=img_np)["image"]
        elif self.transform:
            img_tensor = self.transform(image=img_np)["image"]
        else:
            img_tensor = transforms.ToTensor()(img)

        # ── Clinical features ───────────────────────────────────────────────
        if pid in self.encoded.index:
            enc_row = self.encoded.loc[pid]
            if isinstance(enc_row, pd.DataFrame):
                enc_row = enc_row.iloc[0]
            clinical = enc_row[CLINICAL_COLS].values.astype(np.float32)
        else:
            clinical = np.zeros(len(CLINICAL_COLS), dtype=np.float32)

        # Force image reliance: randomly zero clinical 30% of train batches
        if self.is_train and np.random.rand() < CFG["clinical_dropout_p"]:
            clinical = np.zeros_like(clinical)

        label = LABEL_MAP[row["pathology"]]

        return {
            "image":             img_tensor,
            "clinical_features": torch.tensor(clinical),
            "label":             torch.tensor(label, dtype=torch.long),
            "patient_id":        pid,
        }


class WarmupAwareEarlyStopping(EarlyStopping):
    """EarlyStopping that ignores epochs during image-only warmup."""
    def __init__(self, warmup_epochs: int, **kwargs):
        super().__init__(**kwargs)
        self.warmup_epochs = warmup_epochs

    def on_validation_end(self, trainer, pl_module):
        if trainer.current_epoch < self.warmup_epochs:
            return
        super().on_validation_end(trainer, pl_module)


class MultimodalLit(pl.LightningModule):

    def __init__(self, model, class_weights, cfg):
        super().__init__()
        self.model = model
        self.cfg = cfg
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        self.save_hyperparameters(ignore=["model", "class_weights"])

    def forward(self, images, clinical):
        logits, _ = self.model(images, clinical)
        return logits

    def _step(self, batch, stage):
        warmup = self.cfg.get("warmup_image_only_epochs", 0)
        if self.current_epoch < warmup:
            clinical = torch.zeros_like(batch["clinical_features"])
        else:
            clinical = batch["clinical_features"]
        logits = self(batch["image"], clinical)
        loss   = self.criterion(logits, batch["label"])
        preds  = logits.argmax(dim=1)
        acc    = (preds == batch["label"]).float().mean()
        self.log(f"{stage}_loss", loss, prog_bar=True, on_epoch=True, on_step=False)
        self.log(f"{stage}_acc",  acc,  prog_bar=True, on_epoch=True, on_step=False)
        return loss

    def training_step(self, batch, _):   return self._step(batch, "train")
    def validation_step(self, batch, _): return self._step(batch, "val")
    def test_step(self, batch, _):       return self._step(batch, "test")

    def configure_optimizers(self):
        backbone_params = list(self.model.image_encoder.backbone.parameters())
        head_params = (
            list(self.model.image_encoder.feature_proj.parameters()) +
            list(self.model.image_encoder.norm.parameters()) +
            list(self.model.clinical_encoder.parameters()) +
            list(self.model.fusion.parameters()) +
            list(self.model.classifier.parameters())
        )
        opt = torch.optim.AdamW([
            {"params": backbone_params, "lr": self.cfg["lr"] * 0.1},  # backbone: 10x lower LR
            {"params": head_params,     "lr": self.cfg["lr"]},
        ], weight_decay=self.cfg["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            opt, T_0=30, T_mult=2, eta_min=1e-6
        )
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "epoch"}}


def main():
    pl.seed_everything(42)

    # ── Load CSVs ──────────────────────────────────────────────────────────
    train_full = pd.read_csv(TRAIN_CSV)
    test_df    = pd.read_csv(TEST_CSV)
    enc_train  = pd.read_csv(_ENCODED_CSV)
    enc_test   = pd.read_csv(Path("data/processed/csv/mass_test_encoded.csv"))
    enc_all    = pd.concat([enc_train, enc_test], ignore_index=True)

    # ── Train / Val split ──────────────────────────────────────────────────
    train_df, val_df = train_test_split(
        train_full,
        test_size=CFG["val_split"],
        random_state=42,
        stratify=train_full["pathology"],
    )
    log.info(f"Train={len(train_df)}  Val={len(val_df)}  Test={len(test_df)}")

    # ── Class weights ──────────────────────────────────────────────────────
    classes = np.array(["MALIGNANT", "BENIGN", "BENIGN_WITHOUT_CALLBACK"])
    weights = compute_class_weight("balanced", classes=classes, y=train_df["pathology"].values)
    class_weights = torch.tensor(weights, dtype=torch.float32)
    log.info(f"Class weights: {dict(zip(classes, weights.round(3)))}")

    # ── Datasets ───────────────────────────────────────────────────────────
    train_ds = MappedDataset(train_df, enc_all, augment=get_train_aug(), is_train=True)
    val_ds   = MappedDataset(val_df,   enc_all, augment=get_val_aug(),   is_train=False)
    test_ds  = MappedDataset(test_df,  enc_all, augment=get_val_aug(),   is_train=False)

    train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"],
                              shuffle=True,  num_workers=CFG["num_workers"], drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=CFG["batch_size"],
                              shuffle=False, num_workers=CFG["num_workers"])
    test_loader  = DataLoader(test_ds,  batch_size=CFG["batch_size"],
                              shuffle=False, num_workers=CFG["num_workers"])

    # ── Model ──────────────────────────────────────────────────────────────
    model_cfg = create_model_config(
        clinical_input_dim=CFG["clinical_input_dim"],
        num_classes=CFG["num_classes"],
    )
    model_cfg["backbone"] = CFG["image_backbone"]
    model_cfg["dropout"] = CFG["dropout"]
    model_cfg["fusion_dim"] = CFG["fusion_dim"]
    model = MultimodalClassifier(model_cfg)
    lit   = MultimodalLit(model, class_weights, CFG)

    # ── Callbacks ──────────────────────────────────────────────────────────
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    callbacks = [
        ModelCheckpoint(
            dirpath=str(CKPT_DIR),
            filename="epoch={epoch:02d}-val_loss={val_loss:.3f}-val_acc={val_acc:.3f}",
            monitor="val_acc", mode="max", save_top_k=3, auto_insert_metric_name=False,
        ),
        WarmupAwareEarlyStopping(
            warmup_epochs=CFG["warmup_image_only_epochs"],
            monitor="val_loss", patience=CFG["early_stop_patience"], mode="min",
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    # ── Trainer ────────────────────────────────────────────────────────────
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    trainer = pl.Trainer(
        max_epochs=CFG["max_epochs"],
        callbacks=callbacks,
        logger=CSVLogger(str(LOG_DIR), name="multimodal_real"),
        log_every_n_steps=10,
        deterministic=False,
    )

    log.info("=" * 60)
    log.info("Starting training with REAL mammography images")
    log.info(f"Backbone : {CFG['image_backbone']}")
    log.info(f"Epochs   : {CFG['max_epochs']}  Batch: {CFG['batch_size']}")
    log.info("=" * 60)

    trainer.fit(lit, train_loader, val_loader)

    # ── Test ───────────────────────────────────────────────────────────────
    log.info("\nRunning test set evaluation...")
    test_results = trainer.test(lit, test_loader, ckpt_path="best")
    log.info(f"Test results: {test_results}")

    # Save config + results
    out = {"config": CFG, "test_results": test_results[0]}
    with open(LOG_DIR / "run_summary.json", "w") as f:
        json.dump(out, f, indent=2)

    log.info(f"Best checkpoint: {callbacks[0].best_model_path}")
    log.info("Training complete.")


if __name__ == "__main__":
    main()
