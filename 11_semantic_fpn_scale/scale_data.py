"""Paired train-only relative scaling; evaluation is exactly the native 09 loader."""
from pathlib import Path
import random
import sys

PARENT = Path(__file__).resolve().parents[1] / "09_semantic_fpn_coco"
if str(PARENT) not in sys.path:
    sys.path.append(str(PARENT))

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
import semantic_data as reference_data
from fpn_experiment.randomness import sample_seed

native = reference_data.native
SCALE_RANGE = (0.8, 1.2)
SCALE_POLICY = dict(range=list(SCALE_RANGE), distribution="uniform per image per epoch",
                    preserve_aspect_ratio=True, rounding="round each axis, minimum 1 pixel",
                    image_interpolation="bilinear align_corners=False antialias=True",
                    mask_interpolation="nearest", crop=False, evaluation="unchanged native pixels")


def sample_scale(*, seed, epoch, image_id):
    rng = random.Random(sample_seed(seed=seed, epoch=epoch, image_id=image_id + ":scale_jitter"))
    return rng.uniform(*SCALE_RANGE)


def resize_pair(image, target, scale):
    if not SCALE_RANGE[0] <= scale <= SCALE_RANGE[1]:
        raise ValueError("Scale must be within [0.8, 1.2]")
    if image.ndim != 3 or tuple(image.shape[-2:]) != tuple(target.shape):
        raise ValueError("Image/mask shape mismatch before paired scale")
    h, w = target.shape
    size = (max(1, round(h * scale)), max(1, round(w * scale)))
    if size == (h, w):
        return image, target
    # BGR normalization is affine; interpolating normalized pixels preserves it.
    image = F.interpolate(image.unsqueeze(0), size=size, mode="bilinear",
                          align_corners=False, antialias=True)[0]
    target = F.interpolate(target[None, None].float(), size=size, mode="nearest")[0, 0].long()
    return image.contiguous(), target.contiguous()


class ScaleDataset(reference_data.CocoDataset):
    def __init__(self, ids, *, training=False, seed=42, epoch=0, scale_override=None):
        super().__init__(ids, training=training, seed=seed, epoch=epoch)
        if scale_override is not None and (not training or not SCALE_RANGE[0] <= scale_override <= SCALE_RANGE[1]):
            raise ValueError("Scale override is only allowed for train preflight within [0.8, 1.2]")
        self.scale_override = scale_override

    def __getitem__(self, index):
        item = super().__getitem__(index)
        scale = 1.0
        if self.training:
            scale = self.scale_override if self.scale_override is not None else sample_scale(
                seed=self.seed, epoch=self.epoch, image_id=item["image_id"])
            item["image"], item["target"] = resize_pair(item["image"], item["target"], scale)
        return dict(item, train_scale=scale)


def loader(ids, rows, generator, *, training=False, seed=42, epoch=0, scale_override=None):
    if not training:
        if scale_override is not None:
            raise ValueError("Evaluation must not be rescaled")
        return reference_data.loader(ids, rows, generator, training=False, seed=seed, epoch=epoch)
    return DataLoader(ScaleDataset(ids, training=True, seed=seed, epoch=epoch, scale_override=scale_override),
                      batch_sampler=native.native_batches(ids, rows, training=True, seed=seed, epoch=epoch),
                      num_workers=0, collate_fn=native.collate_native, generator=generator)
