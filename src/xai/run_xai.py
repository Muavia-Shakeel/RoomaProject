"""
XAI analysis for multimodal breast cancer model.

Produces three outputs in results/xai/:
  1. gradcam/        — Grad-CAM heatmaps overlaid on mammogram (per sample)
  2. attention/      — Cross-attention weight bar charts (image regions vs clinical)
  3. clinical_importance.png — Mean absolute gradient of clinical features across test set

Usage (from project root, using DS_env):
    /home/msi/DS_env/bin/python3 src/xai/run_xai.py

Options:
    --n_samples   N    Number of test samples to visualize (default: 20)
    --checkpoint  PATH Checkpoint path (default: best epoch=135)
    --out_dir     DIR  Output directory (default: results/xai)
"""

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent))

from train_with_images import (
    MappedDataset, MultimodalLit, LABEL_MAP, CLINICAL_COLS, CFG, get_val_aug
)
from multimodal_framework import MultimodalClassifier

# ── Constants ──────────────────────────────────────────────────────────────────
CKPT_DEFAULT  = Path("checkpoints/multimodal_real_images/epoch=135-val_loss=0.038-val_acc=0.980.ckpt")
TEST_CSV      = Path("data/processed/csv/mass_test_mapped.csv")
ENC_TRAIN_CSV = Path("data/processed/csv/mass_train_encoded.csv")
ENC_TEST_CSV  = Path("data/processed/csv/mass_test_encoded.csv")
OUT_DIR       = Path("results/xai")

CLASS_NAMES   = [k for k, v in sorted(LABEL_MAP.items(), key=lambda x: x[1])]
# CLASS_NAMES = ['MALIGNANT', 'BENIGN', 'BENIGN_WITHOUT_CALLBACK']


# ── Model loading ──────────────────────────────────────────────────────────────
def load_model(ckpt_path: Path):
    raw    = torch.load(ckpt_path, map_location='cpu')
    cfg    = raw['hyper_parameters'].get('cfg', CFG)
    arch   = {
        'backbone':           cfg.get('image_backbone', 'densenet201'),
        'clinical_input_dim': cfg.get('clinical_input_dim', 48),
        'fusion_dim':         cfg.get('fusion_dim', 256),
        'num_classes':        cfg.get('num_classes', 3),
        'dropout':            cfg.get('dropout', 0.5),
    }
    base   = MultimodalClassifier(arch)
    dummy  = torch.ones(arch['num_classes'])
    lit    = MultimodalLit(model=base, class_weights=dummy, cfg=cfg)
    lit.load_state_dict(raw['state_dict'], strict=False)
    lit.eval()
    return lit, cfg


# ── Data ───────────────────────────────────────────────────────────────────────
def build_test_loader(batch_size=1):
    test_df  = pd.read_csv(TEST_CSV)
    enc_all  = pd.concat([pd.read_csv(ENC_TRAIN_CSV), pd.read_csv(ENC_TEST_CSV)], ignore_index=True)
    ds = MappedDataset(df=test_df, encoded_df=enc_all,
                       transform=get_val_aug(), is_train=False)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)


# ── Grad-CAM ───────────────────────────────────────────────────────────────────
class GradCAM:
    """
    Grad-CAM for DenseNet201 backbone inside MultimodalClassifier.
    Target layer: image_encoder.backbone[0].denseblock4
    """
    def __init__(self, model: MultimodalClassifier):
        self.model      = model
        self.activations = None
        self.gradients   = None

        # Hook onto last dense block (before norm5)
        target = model.image_encoder.backbone[0].denseblock4
        target.register_forward_hook(self._save_activation)
        target.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, images: torch.Tensor, clinical: torch.Tensor, class_idx: int):
        self.model.zero_grad()
        logits, _ = self.model(images, clinical)
        logits[:, class_idx].sum().backward()

        # Global average pool gradients over spatial dims
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (B, C, 1, 1)
        cam     = (weights * self.activations).sum(dim=1)          # (B, H, W)
        cam     = F.relu(cam)

        # Normalize per sample
        B = cam.size(0)
        cam_flat = cam.view(B, -1)
        cam_min  = cam_flat.min(dim=1)[0].view(B, 1, 1)
        cam_max  = cam_flat.max(dim=1)[0].view(B, 1, 1)
        cam      = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        return cam.cpu().numpy()


# ── Attention extractor ────────────────────────────────────────────────────────
def get_attention_weights(model: MultimodalClassifier,
                          images: torch.Tensor,
                          clinical: torch.Tensor):
    """Returns attention_weights from cross-attention fusion."""
    with torch.no_grad():
        _, attn = model(images, clinical)
    # attn shape: (B, num_heads, query_len, key_len) or (B, query_len, key_len)
    # Squeeze to (B, key_len) by averaging over heads and query
    if attn is not None and attn.dim() == 4:
        attn = attn.mean(dim=1).mean(dim=1)   # (B, key_len)
    elif attn is not None and attn.dim() == 3:
        attn = attn.mean(dim=1)               # (B, key_len)
    return attn.cpu().numpy() if attn is not None else None


# ── Plotting helpers ───────────────────────────────────────────────────────────
def save_gradcam(img_tensor: torch.Tensor, cam: np.ndarray,
                 true_label: str, pred_label: str, conf: float,
                 out_path: Path):
    # img_tensor: (3, H, W) normalized
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    img  = img_tensor.permute(1, 2, 0).numpy()
    img  = (img * std + mean).clip(0, 1)

    h, w = img.shape[:2]
    cam_resized = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize((w, h),
                                           Image.BILINEAR)) / 255.0
    heatmap = cm.jet(cam_resized)[:, :, :3]
    overlay = 0.5 * img + 0.5 * heatmap
    overlay = overlay.clip(0, 1)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img);           axes[0].set_title('Original');    axes[0].axis('off')
    axes[1].imshow(cam_resized, cmap='jet'); axes[1].set_title('Grad-CAM'); axes[1].axis('off')
    axes[2].imshow(overlay);       axes[2].set_title('Overlay');     axes[2].axis('off')
    correct = '✓' if true_label == pred_label else '✗'
    fig.suptitle(f'True: {true_label} | Pred: {pred_label} ({conf:.1%}) {correct}', fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def save_attention_chart(attn: np.ndarray, out_path: Path, title: str):
    """Bar chart of attention weights over spatial positions."""
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.bar(range(len(attn)), attn, color='steelblue')
    ax.set_xlabel('Spatial position (flattened image regions)')
    ax.set_ylabel('Attention weight')
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def save_clinical_importance(importance: np.ndarray, col_names: list, out_path: Path):
    """Horizontal bar chart of mean clinical feature importance."""
    sorted_idx  = np.argsort(importance)
    sorted_imp  = importance[sorted_idx]
    sorted_names = [col_names[i] for i in sorted_idx]

    fig_h = max(6, len(col_names) * 0.25)
    fig, ax = plt.subplots(figsize=(10, fig_h))
    ax.barh(range(len(sorted_imp)), sorted_imp, color='tomato')
    ax.set_yticks(range(len(sorted_imp)))
    ax.set_yticklabels(sorted_names, fontsize=7)
    ax.set_xlabel('Mean |gradient| (proxy importance)')
    ax.set_title('Clinical Feature Importance (Gradient-based)')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_samples',  type=int,  default=20)
    parser.add_argument('--checkpoint', type=str,  default=str(CKPT_DEFAULT))
    parser.add_argument('--out_dir',    type=str,  default=str(OUT_DIR))
    args = parser.parse_args()

    out     = Path(args.out_dir)
    gcam_d  = out / 'gradcam';   gcam_d.mkdir(parents=True, exist_ok=True)
    attn_d  = out / 'attention'; attn_d.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    lit, cfg = load_model(Path(args.checkpoint))
    model    = lit.model.to(device)
    gradcam  = GradCAM(model)

    loader = build_test_loader(batch_size=1)

    # Accumulators for clinical importance
    clinical_grads = []
    sample_count   = 0

    for i, batch in enumerate(loader):
        if sample_count >= args.n_samples:
            break

        images   = batch['image'].to(device)
        clinical = batch['clinical_features'].to(device).requires_grad_(True)
        labels   = batch['label']
        pid      = batch['patient_id'][0]

        true_idx  = labels[0].item()
        true_name = CLASS_NAMES[true_idx]

        # Forward for prediction
        with torch.no_grad():
            logits_eval = model(images, clinical.detach())[0]
            probs       = F.softmax(logits_eval, dim=1)[0]
            pred_idx    = probs.argmax().item()
            pred_name   = CLASS_NAMES[pred_idx]
            conf        = probs[pred_idx].item()

        # ── Grad-CAM ──────────────────────────────────────────────────────
        try:
            model.zero_grad()
            cam = gradcam(images, clinical.detach(), pred_idx)  # (1, H, W)
            out_path = gcam_d / f"{i:04d}_{pid}_{true_name}_pred{pred_name}.png"
            save_gradcam(images[0].cpu(), cam[0], true_name, pred_name, conf, out_path)
        except Exception as e:
            print(f"  GradCAM failed sample {i}: {e}")

        # ── Attention weights ──────────────────────────────────────────────
        attn = get_attention_weights(model, images, clinical.detach())
        if attn is not None:
            out_path = attn_d / f"{i:04d}_{pid}_{true_name}.png"
            save_attention_chart(
                attn[0], out_path,
                f"Cross-attention  |  True: {true_name}  Pred: {pred_name} ({conf:.1%})"
            )

        # ── Clinical gradient importance ───────────────────────────────────
        try:
            clinical_req = batch['clinical_features'].to(device).requires_grad_(True)
            logits_g, _  = model(images, clinical_req)
            logits_g[:, pred_idx].sum().backward()
            grad = clinical_req.grad[0].abs().cpu().numpy()
            clinical_grads.append(grad)
        except Exception as e:
            print(f"  Clinical grad failed sample {i}: {e}")

        sample_count += 1
        if sample_count % 5 == 0:
            print(f"  Processed {sample_count}/{args.n_samples}")

    # ── Clinical importance summary plot ──────────────────────────────────
    if clinical_grads:
        mean_imp = np.stack(clinical_grads).mean(axis=0)
        save_clinical_importance(mean_imp, CLINICAL_COLS, out / 'clinical_importance.png')
        print(f"\nTop 10 most important clinical features:")
        top_idx = np.argsort(mean_imp)[::-1][:10]
        for rank, idx in enumerate(top_idx, 1):
            print(f"  {rank:2d}. {CLINICAL_COLS[idx]:45s} {mean_imp[idx]:.4f}")

    print(f"\nDone. Outputs in {out}/")
    print(f"  {gcam_d}/       — {len(list(gcam_d.glob('*.png')))} Grad-CAM images")
    print(f"  {attn_d}/       — {len(list(attn_d.glob('*.png')))} attention charts")
    print(f"  {out}/clinical_importance.png")


if __name__ == '__main__':
    main()
