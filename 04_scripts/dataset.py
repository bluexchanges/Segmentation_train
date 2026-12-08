import os
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

CLASS_NAMES = [
    "Background", "Bottle", "Chair", "Dining table",
    "Potted plant", "Sofa", "TV/Monitor"
]

CLASS_COLORS = np.array([
    [0, 0, 0],        # 0: Background
    [230, 25, 75],    # 1: Bottle
    [60, 180, 75],    # 2: Chair
    [255, 225, 25],   # 3: Dining table
    [0, 130, 200],    # 4: Potted plant
    [245, 130, 48],   # 5: Sofa
    [145, 30, 180],   # 6: TV/Monitor
], dtype=np.uint8)


class FilteredIndoorDataset(Dataset):
    def __init__(self, split_dir: str, img_size: int = 256, augment: bool = False):
        self.img_dir = os.path.join(split_dir, "images")
        self.mask_dir = os.path.join(split_dir, "masks")
        self.img_files = sorted([f for f in os.listdir(self.img_dir) if f.endswith(".jpg")])
        self.img_size = img_size
        self.augment = augment
        self.img_transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_name = self.img_files[idx]
        stem = os.path.splitext(img_name)[0]

        img = Image.open(os.path.join(self.img_dir, img_name)).convert("RGB")
        mask = Image.open(os.path.join(self.mask_dir, f"{stem}.png"))

        img = img.resize((self.img_size, self.img_size), resample=Image.BILINEAR)
        mask = mask.resize((self.img_size, self.img_size), resample=Image.NEAREST)

        if self.augment and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        return self.img_transform(img), torch.from_numpy(np.array(mask)).long()