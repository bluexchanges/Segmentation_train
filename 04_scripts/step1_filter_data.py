import os
import shutil
import random
import numpy as np
from PIL import Image

VOC_DIR = "./01_raw_data/VOCdevkit/VOC2012"
OUT_DIR = "./02_filtered_dataset_200"

TOTAL_IMAGES = 200
TRAIN_COUNT = 160
MIN_PIXELS = 500
SEED = 42

INDOOR_MAP = {5: 1, 9: 2, 11: 3, 16: 4, 18: 5, 20: 6}
CLASS_NAMES = [
    "Background", "Bottle", "Chair", "Dining table",
    "Potted plant", "Sofa", "TV/Monitor"
]
CLASS_COLORS = np.array([
    [0, 0, 0],        # 0: Background
    [230, 25, 75],    # 1: Bottle (Đỏ)
    [60, 180, 75],    # 2: Chair (Xanh lá)
    [255, 225, 25],   # 3: Dining table (Vàng)
    [0, 130, 200],    # 4: Potted plant (Xanh dương)
    [245, 130, 48],   # 5: Sofa (Cam)
    [145, 30, 180],   # 6: TV/Monitor (Tím)
], dtype=np.uint8)


def remap_mask(mask_np: np.ndarray) -> np.ndarray:
    new_mask = np.zeros_like(mask_np, dtype=np.uint8)
    for old_id, new_id in INDOOR_MAP.items():
        new_mask[mask_np == old_id] = new_id
    new_mask[mask_np == 255] = 255
    return new_mask


def save_preview(img_path: str, new_mask: np.ndarray, save_path: str):
    img_np = np.array(Image.open(img_path).convert("RGB"))
    color_mask = np.zeros_like(img_np)
    for c in range(1, len(CLASS_COLORS)):
        color_mask[new_mask == c] = CLASS_COLORS[c]

    overlay = img_np.copy()
    fg = (new_mask > 0) & (new_mask != 255)
    overlay[fg] = (0.4 * img_np[fg] + 0.6 * color_mask[fg]).astype(np.uint8)
    combined = np.concatenate([img_np, overlay], axis=1)
    Image.fromarray(combined).save(save_path)


def main():
    rng = random.Random(SEED)
    txt_path = os.path.join(VOC_DIR, "ImageSets", "Segmentation", "trainval.txt")
    jpg_dir = os.path.join(VOC_DIR, "JPEGImages")
    mask_dir = os.path.join(VOC_DIR, "SegmentationClass")

    with open(txt_path, "r") as f:
        all_ids = [line.strip() for line in f if line.strip()]

    class_to_ids = {old_id: [] for old_id in INDOOR_MAP}
    for img_id in all_ids:
        mask_np = np.array(Image.open(os.path.join(mask_dir, f"{img_id}.png")))
        for old_id in INDOOR_MAP:
            if (mask_np == old_id).sum() >= MIN_PIXELS:
                class_to_ids[old_id].append(img_id)

    for old_id in class_to_ids:
        rng.shuffle(class_to_ids[old_id])

    # Chọn xoay vòng qua 6 class để phân bố đồng đều
    selected, selected_set = [], set()
    pointers = {old_id: 0 for old_id in INDOOR_MAP}
    target_ids = list(INDOOR_MAP.keys())

    while len(selected) < TOTAL_IMAGES:
        added = False
        for old_id in target_ids:
            ids_list = class_to_ids[old_id]
            while pointers[old_id] < len(ids_list):
                cand = ids_list[pointers[old_id]]
                pointers[old_id] += 1
                if cand not in selected_set:
                    selected.append(cand)
                    selected_set.add(cand)
                    added = True
                    break
            if len(selected) == TOTAL_IMAGES:
                break
        if not added:
            break

    rng.shuffle(selected)
    splits = {"train": selected[:TRAIN_COUNT], "val": selected[TRAIN_COUNT:TOTAL_IMAGES]}

    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    preview_dir = os.path.join(OUT_DIR, "preview")
    os.makedirs(preview_dir, exist_ok=True)

    preview_count = 0
    for split_name, id_list in splits.items():
        out_img_dir = os.path.join(OUT_DIR, split_name, "images")
        out_mask_dir = os.path.join(OUT_DIR, split_name, "masks")
        os.makedirs(out_img_dir, exist_ok=True)
        os.makedirs(out_mask_dir, exist_ok=True)

        counts = {c: 0 for c in range(1, 7)}
        for img_id in id_list:
            src_img = os.path.join(jpg_dir, f"{img_id}.jpg")
            src_mask = os.path.join(mask_dir, f"{img_id}.png")

            shutil.copy2(src_img, os.path.join(out_img_dir, f"{img_id}.jpg"))
            new_mask = remap_mask(np.array(Image.open(src_mask)))
            Image.fromarray(new_mask, mode="L").save(os.path.join(out_mask_dir, f"{img_id}.png"))

            for c in range(1, 7):
                if c in new_mask:
                    counts[c] += 1

            if preview_count < 20:
                save_preview(src_img, new_mask, os.path.join(preview_dir, f"{split_name}_{img_id}.jpg"))
                preview_count += 1

        print(f"\n[{split_name.upper()}] {len(id_list)} ảnh:")
        for c in range(1, 7):
            print(f"  - {CLASS_NAMES[c]:13s}: {counts[c]:2d} ảnh")

    print(f"\nHoàn tất! Dataset riêng lưu tại: {OUT_DIR}")


if __name__ == "__main__":
    main()