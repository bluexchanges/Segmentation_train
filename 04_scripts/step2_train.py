import os
import json
import time
import random
import argparse
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import FilteredIndoorDataset, CLASS_NAMES
from model import ResNet18Segmentation


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes=7):
    model.eval()
    total_loss = 0.0
    inter = torch.zeros(num_classes, device=device)
    union = torch.zeros(num_classes, device=device)
    correct_px, valid_px = 0, 0

    for imgs, masks in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        logits = model(imgs)
        total_loss += criterion(logits, masks).item() * imgs.size(0)

        preds = logits.argmax(dim=1)
        valid = masks != 255
        correct_px += ((preds == masks) & valid).sum().item()
        valid_px += valid.sum().item()

        for c in range(num_classes):
            pred_c = (preds == c) & valid
            mask_c = (masks == c) & valid
            inter[c] += (pred_c & mask_c).sum()
            union[c] += (pred_c | mask_c).sum()

    iou = inter / (union + 1e-6)
    valid_c = union > 0
    miou_all = iou[valid_c].mean().item()
    fg_valid = valid_c[1:]
    miou_fg = iou[1:][fg_valid].mean().item() if fg_valid.any() else 0.0
    pix_acc = correct_px / max(valid_px, 1)
    return total_loss / len(loader.dataset), miou_all, miou_fg, pix_acc, iou.cpu().tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["frozen", "full"], required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--img_size", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.img_size % 32 != 0:
        raise ValueError("img_size bắt buộc phải chia hết cho 32 (ví dụ: 128, 160, 192, 224, 256).")

    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    freeze_backbone = args.mode == "frozen"

    save_dir = "./05_results/mode1_frozen" if freeze_backbone else "./05_results/mode2_full"
    os.makedirs(save_dir, exist_ok=True)

    train_ds = FilteredIndoorDataset("./02_filtered_dataset_200/train", args.img_size, augment=True)
    val_ds = FilteredIndoorDataset("./02_filtered_dataset_200/val", args.img_size, augment=False)

    # Đặt num_workers=0 trên Windows để tránh lỗi đa tiến trình
    workers = 0 if os.name == "nt" else 2
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=workers, pin_memory=(device == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=workers, pin_memory=(device == "cuda"))

    model = ResNet18Segmentation(num_classes=7, freeze_backbone=freeze_backbone).to(device)
    class_weights = torch.tensor([0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=255)

    if freeze_backbone:
        optimizer = torch.optim.AdamW(model.head.parameters(), lr=1e-3, weight_decay=1e-4)
    else:
        optimizer = torch.optim.AdamW([
            {"params": model.backbone.parameters(), "lr": 1e-4},
            {"params": model.head.parameters(), "lr": 1e-3},
        ], weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"=== MODE: {args.mode.upper()} | Device: {device} | img_size: {args.img_size} | Params: {trainable_params:,} ===")
    history = {"train_loss": [], "val_loss": [], "miou_all": [], "miou_fg": [], "pix_acc": []}
    best_fg_miou = -1.0
    best_path = os.path.join(save_dir, "best.pt")

    start = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), masks)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
        scheduler.step()

        train_loss = running_loss / len(train_loader.dataset)
        val_loss, miou_all, miou_fg, pix_acc, _ = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["miou_all"].append(miou_all)
        history["miou_fg"].append(miou_fg)
        history["pix_acc"].append(pix_acc)

        if miou_fg > best_fg_miou:
            best_fg_miou = miou_fg
            torch.save(model.state_dict(), best_path)

        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print(f"Epoch {ep:02d}/{args.epochs} | TrainLoss: {train_loss:.4f} | "
                  f"ValLoss: {val_loss:.4f} | mIoU(7): {miou_all:.4f} | FG-mIoU(6): {miou_fg:.4f}")

    elapsed = time.time() - start
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    _, best_all, best_fg, best_acc, per_class = evaluate(model, val_loader, criterion, device)

    summary = {
        "mode": args.mode,
        "img_size": args.img_size,
        "epochs": args.epochs,
        "trainable_params": trainable_params,
        "train_time_sec": round(elapsed, 2),
        "best_miou_all": round(best_all, 4),
        "best_miou_fg": round(best_fg, 4),
        "best_pix_acc": round(best_acc, 4),
        "per_class_iou": {CLASS_NAMES[i]: round(per_class[i], 4) for i in range(7)},
    }

    with open(os.path.join(save_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    with open(os.path.join(save_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nĐã lưu kết quả tại: {save_dir}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()