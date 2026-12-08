import os
import json
import argparse
import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import torch
import torchvision.transforms as T

from dataset import CLASS_NAMES, CLASS_COLORS
from model import ResNet18Segmentation

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def decode_mask(mask_2d: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*mask_2d.shape, 3), dtype=np.uint8)
    for c in range(len(CLASS_COLORS)):
        rgb[mask_2d == c] = CLASS_COLORS[c]
    return rgb


@torch.no_grad()
def predict_one(model, img_path: str, img_size: int, device: str, save_path: str):
    orig_img = Image.open(img_path).convert("RGB")
    orig_w, orig_h = orig_img.size

    transform = T.Compose([
        T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    inp = transform(orig_img).unsqueeze(0).to(device)
    logits = model(inp)
    pred_small = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

    # Phóng mask về đúng tỷ lệ ảnh gốc bằng NEAREST để không bị méo hình hay lệch nhãn
    pred_full = np.array(
        Image.fromarray(pred_small, mode="L").resize((orig_w, orig_h), resample=Image.NEAREST)
    )

    orig_np = np.array(orig_img)
    color_mask = decode_mask(pred_full)

    overlay = orig_np.copy()
    fg = pred_full > 0
    overlay[fg] = (0.45 * orig_np[fg] + 0.55 * color_mask[fg]).astype(np.uint8)

    # In các đồ vật phát hiện được ra Terminal
    total_px = pred_full.size
    found = []
    for c in range(1, len(CLASS_NAMES)):
        ratio = (pred_full == c).sum() / total_px * 100
        if ratio >= 0.5:  # Chỉ liệt kê class chiếm từ 0.5% diện tích ảnh trở lên
            found.append(f"{CLASS_NAMES[c]} ({ratio:.1f}%)")
    print(f"- {os.path.basename(img_path)} -> Phát hiện: {', '.join(found) if found else 'Chỉ có nền (Background)'}")

    # Vẽ 3 cột: Ảnh gốc | Mask dự đoán | Phủ màu lên ảnh gốc
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    titles = ["Ảnh gốc", "Mask dự đoán", "Overlay (Phủ màu)"]
    for ax, panel, title in zip(axes, [orig_np, color_mask, overlay], titles):
        ax.imshow(panel)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")

    patches = [mpatches.Patch(color=CLASS_COLORS[i] / 255.0, label=CLASS_NAMES[i]) for i in range(1, len(CLASS_NAMES))]
    fig.legend(handles=patches, loc="lower center", ncol=6, frameon=True)
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["frozen", "full"], default="frozen", help="Chọn trọng số Mode 1 hay Mode 2")
    parser.add_argument("--image", type=str, default=None, help="Đường dẫn tới 1 ảnh bất kỳ (bỏ trống sẽ lấy 3 ảnh từ tập val)")
    args = parser.parse_args()

    res_dir = os.path.join(BASE_DIR, "05_results", "mode1_frozen" if args.mode == "frozen" else "mode2_full")
    ckpt_path = os.path.join(res_dir, "best.pt")
    summary_path = os.path.join(res_dir, "summary.json")

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Chưa thấy file trọng số {ckpt_path}. Hãy chạy step2_train.py --mode {args.mode} trước.")

    img_size = 160
    if os.path.exists(summary_path):
        with open(summary_path, "r") as f:
            img_size = json.load(f).get("img_size", 160)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights_dir = os.path.join(BASE_DIR, "03_pretrained_weights")
    model = ResNet18Segmentation(num_classes=7, freeze_backbone=(args.mode == "frozen"), weights_dir=weights_dir).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    out_dir = os.path.join(BASE_DIR, "05_results", "predictions", args.mode)
    os.makedirs(out_dir, exist_ok=True)

    if args.image:
        img_list = [args.image]
    else:
        val_dir = os.path.join(BASE_DIR, "02_filtered_dataset_200", "val", "images")
        img_list = [os.path.join(val_dir, f) for f in sorted(os.listdir(val_dir)) if f.endswith(".jpg")][:3]

    print(f"Đang dự đoán bằng model [{args.mode.upper()}] (img_size={img_size})...")
    for img_path in img_list:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        save_path = os.path.join(out_dir, f"pred_{stem}.png")
        predict_one(model, img_path, img_size, device, save_path)

    print(f"\nXong! Mở thư mục để xem ảnh kết quả: {out_dir}")


if __name__ == "__main__":
    main()