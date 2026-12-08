import os
import json
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch

from dataset import FilteredIndoorDataset, CLASS_NAMES, CLASS_COLORS
from model import ResNet18Segmentation

FROZEN_DIR = "./05_results/mode1_frozen"
FULL_DIR = "./05_results/mode2_full"
COMP_DIR = "./05_results/comparison"
os.makedirs(COMP_DIR, exist_ok=True)


def decode_mask(mask_2d):
    rgb = np.zeros((*mask_2d.shape, 3), dtype=np.uint8)
    for c in range(len(CLASS_COLORS)):
        rgb[mask_2d == c] = CLASS_COLORS[c]
    rgb[mask_2d == 255] = [180, 180, 180]
    return rgb


def unnormalize(img_tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (img_tensor.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def plot_curves(hist_f, hist_full):
    epochs_f = range(1, len(hist_f["train_loss"]) + 1)
    epochs_full = range(1, len(hist_full["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(epochs_f, hist_f["train_loss"], "--", label="Frozen - Train")
    axes[0].plot(epochs_f, hist_f["val_loss"], "-", label="Frozen - Val")
    axes[0].plot(epochs_full, hist_full["train_loss"], "--", label="Full - Train")
    axes[0].plot(epochs_full, hist_full["val_loss"], "-", label="Full - Val")
    axes[0].set_title("Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs_f, hist_f["miou_fg"], "-o", markersize=3, label="Mode 1: Frozen (FG-mIoU)")
    axes[1].plot(epochs_full, hist_full["miou_fg"], "-s", markersize=3, label="Mode 2: Full Fine-tune (FG-mIoU)")
    axes[1].set_title("Validation FG-mIoU (6 đồ vật trong nhà)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mIoU")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(COMP_DIR, "comparison_curves.png"), dpi=150)
    plt.close()


@torch.no_grad()
def save_visual_grid(device, img_size=160, num_samples=5):
    val_ds = FilteredIndoorDataset("./02_filtered_dataset_200/val", img_size=img_size, augment=False)

    m_frozen = ResNet18Segmentation(num_classes=7, freeze_backbone=True).to(device)
    m_frozen.load_state_dict(torch.load(os.path.join(FROZEN_DIR, "best.pt"), map_location=device, weights_only=True))
    m_frozen.eval()

    m_full = ResNet18Segmentation(num_classes=7, freeze_backbone=False).to(device)
    m_full.load_state_dict(torch.load(os.path.join(FULL_DIR, "best.pt"), map_location=device, weights_only=True))
    m_full.eval()

    fig, axes = plt.subplots(num_samples, 4, figsize=(14, 3.2 * num_samples))
    titles = ["Ảnh gốc", "Ground Truth", "Mode 1: Frozen", "Mode 2: Full Fine-tune"]

    for row in range(num_samples):
        img_t, mask_t = val_ds[row]
        inp = img_t.unsqueeze(0).to(device)
        pred_f = m_frozen(inp).argmax(dim=1)[0].cpu().numpy()
        pred_full = m_full(inp).argmax(dim=1)[0].cpu().numpy()

        panels = [unnormalize(img_t), decode_mask(mask_t.numpy()), decode_mask(pred_f), decode_mask(pred_full)]
        for col in range(4):
            axes[row, col].imshow(panels[col])
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(titles[col], fontsize=11, fontweight="bold")

    patches = [mpatches.Patch(color=CLASS_COLORS[i] / 255.0, label=CLASS_NAMES[i]) for i in range(1, 7)]
    fig.legend(handles=patches, loc="lower center", ncol=6, frameon=True)
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(os.path.join(COMP_DIR, "visual_comparison.png"), dpi=150)
    plt.close()


def main():
    with open(os.path.join(FROZEN_DIR, "history.json")) as f: hist_f = json.load(f)
    with open(os.path.join(FULL_DIR, "history.json")) as f: hist_full = json.load(f)
    with open(os.path.join(FROZEN_DIR, "summary.json")) as f: sum_f = json.load(f)
    with open(os.path.join(FULL_DIR, "summary.json")) as f: sum_full = json.load(f)

    img_size = sum_full.get("img_size", 160)
    plot_curves(hist_f, hist_full)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    save_visual_grid(device, img_size=img_size, num_samples=5)

    print("\n================ BẢNG SO SÁNH 2 CHẾ ĐỘ ================")
    print(f"{'Chỉ số':<22} | {'Mode 1: Frozen':>15} | {'Mode 2: Full':>15}")
    print("-" * 58)
    print(f"{'Trainable Params':<22} | {sum_f['trainable_params']:>15,} | {sum_full['trainable_params']:>15,}")
    print(f"{'Train Time (s)':<22} | {sum_f['train_time_sec']:>15.2f} | {sum_full['train_time_sec']:>15.2f}")
    print(f"{'Best mIoU (7 class)':<22} | {sum_f['best_miou_all']:>15.4f} | {sum_full['best_miou_all']:>15.4f}")
    print(f"{'Best FG-mIoU (6 vật)':<22} | {sum_f['best_miou_fg']:>15.4f} | {sum_full['best_miou_fg']:>15.4f}")
    print(f"{'Best Pixel Acc':<22} | {sum_f['best_pix_acc']:>15.4f} | {sum_full['best_pix_acc']:>15.4f}")
    print("\n--- IoU chi tiết từng đồ vật ---")
    for name in CLASS_NAMES[1:]:
        print(f"{name:<22} | {sum_f['per_class_iou'][name]:>15.4f} | {sum_full['per_class_iou'][name]:>15.4f}")
    print(f"\nBiểu đồ và ảnh đối chiếu đã lưu tại: {COMP_DIR}")


if __name__ == "__main__":
    main()