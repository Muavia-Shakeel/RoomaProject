"""
Evaluate checkpoints/multimodal_real_images/*.ckpt on the held-out test set.

This script mirrors train_with_images.py exactly:
  - LABEL_MAP: MALIGNANT=0, BENIGN=1, BENIGN_WITHOUT_CALLBACK=2
  - Test set: data/processed/csv/mass_test_mapped.csv  (separate file, no split needed)
  - Clinical features: 48-col encoded CSV joined on patient_id
  - Dataset class: MappedDataset (image_path from mapped CSV)
  - Model class: MultimodalLit from train_with_images.py

Usage (from project root):
    python src/evaluate_checkpoint.py \
        --checkpoint checkpoints/multimodal_real_images/epoch=135-val_loss=0.038-val_acc=0.980.ckpt

    # All checkpoints ranked:
    python src/evaluate_checkpoint.py \
        --checkpoint_dir checkpoints/multimodal_real_images
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))

# Import everything from the actual training script so we get exact classes
from train_with_images import (
    MappedDataset,
    MultimodalLit,
    LABEL_MAP,
    CLINICAL_COLS,
    CFG,
    get_val_aug,
)
from multimodal_framework import MultimodalClassifier, create_model_config

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# Invert label map for display
CLASS_NAMES = [k for k, v in sorted(LABEL_MAP.items(), key=lambda x: x[1])]

TRAIN_CSV   = Path("data/processed/csv/mass_train_mapped.csv")
TEST_CSV    = Path("data/processed/csv/mass_test_mapped.csv")
ENC_TRAIN   = Path("data/processed/csv/mass_train_encoded.csv")
ENC_TEST    = Path("data/processed/csv/mass_test_encoded.csv")


def build_test_loader(batch_size=32):
    test_df  = pd.read_csv(TEST_CSV)
    enc_test = pd.read_csv(ENC_TEST)
    # Combine encodings so patient_id lookup works for both splits
    enc_train = pd.read_csv(ENC_TRAIN)
    enc_all   = pd.concat([enc_train, enc_test], ignore_index=True)

    logger.info(f"Test set: {len(test_df)} samples")
    for cls, cnt in test_df['pathology'].value_counts().items():
        logger.info(f"  {cls:30s}: {cnt} ({100*cnt/len(test_df):.1f}%)")

    dataset = MappedDataset(
        df=test_df,
        encoded_df=enc_all,
        transform=get_val_aug(),
        augment=None,
        is_train=False,
    )
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=2, pin_memory=torch.cuda.is_available(),
    )


def load_model(checkpoint_path):
    logger.info(f"Loading: {checkpoint_path}")
    raw    = torch.load(checkpoint_path, map_location='cpu')
    hparams = raw.get('hyper_parameters', {})
    cfg    = hparams.get('cfg', CFG)  # fall back to default CFG if not saved

    # Build MultimodalClassifier with correct backbone key
    arch_cfg = {
        'backbone':          cfg.get('image_backbone', 'densenet201'),
        'clinical_input_dim': cfg.get('clinical_input_dim', len(CLINICAL_COLS)),
        'fusion_dim':        cfg.get('fusion_dim', 256),
        'num_classes':       cfg.get('num_classes', 3),
        'dropout':           cfg.get('dropout', 0.5),
    }
    base_model = MultimodalClassifier(arch_cfg)

    # Dummy weight tensor — only model.* keys matter for inference
    dummy_weights = torch.ones(cfg.get('num_classes', 3))
    lit = MultimodalLit(model=base_model, class_weights=dummy_weights, cfg=cfg)

    missing, unexpected = lit.load_state_dict(raw['state_dict'], strict=False)
    if [k for k in missing if 'criterion' not in k]:
        logger.warning(f"Missing non-criterion keys: {[k for k in missing if 'criterion' not in k][:5]}")
    if unexpected:
        logger.warning(f"Unexpected keys: {unexpected[:5]}")

    lit.eval()
    return lit


def evaluate(model, dataloader, device):
    model.to(device)
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in dataloader:
            images   = batch['image'].to(device)
            clinical = batch['clinical_features'].to(device)
            labels   = batch['label']

            logits = model(images, clinical)
            preds  = logits.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    return np.array(all_preds), np.array(all_labels)


def print_report(preds, labels, checkpoint_name):
    acc  = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, average='macro', zero_division=0)
    rec  = recall_score(labels, preds, average='macro', zero_division=0)
    f1   = f1_score(labels, preds, average='macro', zero_division=0)
    cm   = confusion_matrix(labels, preds)

    print("\n" + "=" * 60)
    print(f"CHECKPOINT : {checkpoint_name}")
    print(f"LABEL ORDER: {CLASS_NAMES}")
    print("=" * 60)
    print(f"  Test Accuracy  : {acc*100:.2f}%")
    print(f"  Macro Precision: {prec*100:.2f}%")
    print(f"  Macro Recall   : {rec*100:.2f}%")
    print(f"  Macro F1-Score : {f1*100:.2f}%")
    print()
    print("Per-class report:")
    print(classification_report(labels, preds, target_names=CLASS_NAMES, zero_division=0))
    print("Confusion matrix (rows=true, cols=pred):")
    print(cm)
    print("=" * 60)

    if acc > 0.90:
        print("\n⚠  Test acc >90% — verify no train/test leakage in mapped CSVs.")

    return {'checkpoint': checkpoint_name, 'accuracy': acc,
            'precision': prec, 'recall': rec, 'f1': f1}


def run_eval(checkpoint_path, batch_size=32):
    device      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")
    test_loader = build_test_loader(batch_size)
    model       = load_model(checkpoint_path)
    preds, labels = evaluate(model, test_loader, device)
    return print_report(preds, labels, Path(checkpoint_path).name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint',     type=str)
    parser.add_argument('--checkpoint_dir', type=str)
    parser.add_argument('--batch_size',     type=int, default=32)
    args = parser.parse_args()

    if not args.checkpoint and not args.checkpoint_dir:
        parser.error("Provide --checkpoint or --checkpoint_dir")

    checkpoints = []
    if args.checkpoint:
        checkpoints.append(args.checkpoint)
    if args.checkpoint_dir:
        checkpoints.extend(sorted(Path(args.checkpoint_dir).glob('*.ckpt')))

    results = []
    for ckpt in checkpoints:
        try:
            results.append(run_eval(str(ckpt), args.batch_size))
        except Exception as e:
            logger.error(f"Failed on {ckpt}: {e}", exc_info=True)

    if len(results) > 1:
        print("\n" + "=" * 60)
        print("RANKING BY TEST ACCURACY")
        print("=" * 60)
        for r in sorted(results, key=lambda x: x['accuracy'], reverse=True):
            print(f"  {r['accuracy']*100:.2f}%  {r['checkpoint']}")


if __name__ == '__main__':
    main()
