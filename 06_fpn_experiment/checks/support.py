"""Shared fixtures; never import the demo or implement the system under test."""
import importlib
from pathlib import Path
import unittest

EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parent
VOC = REPO / "01_raw_data" / "VOCdevkit" / "VOC2012"
WEIGHTS = REPO / "03_pretrained_weights" / "checkpoints" / "resnet18-f37072fd.pth"
VOC_CLASSES = (5, 9, 11, 16, 18, 20)
SIZES = {"train": 140, "val": 30, "test": 30}
QUOTAS = {"train": 20, "val": 5, "test": 4}


class ContractCase(unittest.TestCase):
    group = "unit"
    requires = ()
    artifact_paths = ()
    needs_cuda = False

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        for name in cls.requires:
            importlib.import_module(name)

    def module(self, name):
        return importlib.import_module("fpn_experiment." + name)


def records():
    """Small objects (one target pixel) must remain eligible."""
    rows = []
    for c, voc_class in enumerate(VOC_CLASSES):
        for i in range(60):
            counts = {0: 99, voc_class: 1, 255: 2}
            if i % 10 == 0:
                counts[VOC_CLASSES[(c + 1) % 6]] = 3
            rows.append({"image_id": f"indoor_{c}_{i:03d}", "pixel_counts": counts})
    rows.extend(
        {"image_id": f"other_{i:03d}", "pixel_counts": {0: 80, 15: 20}}
        for i in range(10)
    )
    return rows


def valid_splits(rows):
    """Independent fixture: no call to the production split generator."""
    result = {name: [] for name in SIZES}
    for c in range(6):
        ids = [f"indoor_{c}_{i:03d}" for i in range(60)]
        result["train"].extend(ids[:20])
        result["val"].extend(ids[20:25])
        result["test"].extend(ids[25:29])
    used = set(sum(result.values(), []))
    unused = [r["image_id"] for r in rows if r["image_id"] not in used
              and any(k in VOC_CLASSES and v > 0 for k, v in r["pixel_counts"].items())]
    for name, size in SIZES.items():
        count = size - len(result[name])
        result[name].extend(unused[:count])
        del unused[:count]
    return result


def config(mode="head_only", seed=42):
    """Checkpoint fixtures, not a replacement implementation of baseline_config."""
    return {"mode": mode, "seed": seed, "split_seed": 42,
            "image_size": 320, "batch_size": 8, "max_epochs": 50}


def assert_nested_equal(case, left, right):
    """Compare complete serialized states, including optimizer tensors."""
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and isinstance(left, torch.Tensor):
        case.assertIsInstance(right, torch.Tensor)
        case.assertEqual(left.dtype, right.dtype)
        case.assertEqual(left.shape, right.shape)
        case.assertTrue(torch.equal(left, right), "Tensor state changed")
    elif isinstance(left, dict):
        case.assertEqual(set(left), set(right))
        for key in left:
            assert_nested_equal(case, left[key], right[key])
    elif isinstance(left, (list, tuple)):
        case.assertEqual(type(left), type(right))
        case.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            assert_nested_equal(case, a, b)
    else:
        case.assertEqual(left, right)
