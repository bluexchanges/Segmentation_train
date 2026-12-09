"""Experiment 11: restore 09B learning rates and add only paired scale augmentation."""
import copy
import hashlib
import importlib.util
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / "09_semantic_fpn_coco"
if str(PARENT) not in sys.path:
    sys.path.append(str(PARENT))

import torch
import semantic_experiment as reference
from scale_data import native, loader, SCALE_POLICY, SCALE_RANGE
from semantic_model import build_model
from download_assets import MODEL_PATH
from fpn_experiment.io import json_read, json_write

MODE = "full_finetune"
_ENGINE = None
_CONFIG_CHANGES = {"protocol", "augmentation", "geometry", "image_size", "scale_augmentation"}


def protocol_hashes():
    hashes = reference.protocol_hashes()
    locked = json_read(PARENT / "experiment.lock.json")["source_hashes"]
    if any(locked.get(key) != value for key, value in hashes.items()):
        raise ValueError("Frozen experiment 09 source/weights differ from its lock")
    hashes["scale_code"] = hashlib.sha256(b"".join(
        p.name.encode() + p.read_bytes() for p in sorted(ROOT.glob("*.py")))).hexdigest()
    return hashes


def make_config(mode, manifest):
    if mode != MODE:
        raise ValueError("Experiment 11 tests scale augmentation in full_finetune only")
    config = reference.make_config(mode, manifest)
    config.update(protocol="semantic_fpn_r50_coco_scale_v1",
                  augmentation=config["augmentation"].removesuffix("; no resize/scale/crop")
                  + "; paired relative scale U(0.8,1.2) in training only; no crop",
                  geometry="train: aspect-preserving relative scale, no crop; eval: original pixels; pad to batch max multiple of 32",
                  image_size="train native x U(0.8,1.2); eval native",
                  scale_augmentation=copy.deepcopy(SCALE_POLICY))
    return config


def validate_comparison_configs(before, after):
    if before.get("mode") != MODE or after.get("mode") != MODE:
        raise ValueError("Compare matching full_finetune runs only")
    if before.get("backbone_lr") != 1e-4 or after.get("backbone_lr") != 1e-4:
        raise ValueError("Restore reference 09B backbone LR 1e-4 for this trial")
    if {k: v for k, v in before.items() if k not in _CONFIG_CHANGES} != {
            k: v for k, v in after.items() if k not in _CONFIG_CHANGES}:
        raise ValueError("Unexpected change beyond scale augmentation/protocol; preserve the reference config/environment")
    expected_aug = (before["augmentation"].removesuffix("; no resize/scale/crop")
                    + "; paired relative scale U(0.8,1.2) in training only; no crop")
    if (after.get("scale_augmentation") != SCALE_POLICY or after.get("augmentation") != expected_aug
            or before.get("scale_augmentation") is not None
            or after.get("geometry") != "train: aspect-preserving relative scale, no crop; eval: original pixels; pad to batch max multiple of 32"
            or after.get("image_size") != "train native x U(0.8,1.2); eval native"
            or after.get("protocol") != "semantic_fpn_r50_coco_scale_v1"):
        raise ValueError("Unexpected scale policy")


def engine():
    global _ENGINE
    if _ENGINE is None:
        protocol_hashes()
        spec = importlib.util.spec_from_file_location("_scale_training_engine", reference.NATIVE_ROOT / "expanded_train.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.ROOT, module.WEIGHTS = ROOT, MODEL_PATH
        module.loader, module.build_model = loader, build_model
        module.make_config, module.protocol_hashes = make_config, protocol_hashes
        _ENGINE = module
    return _ENGINE


def preflight_is_current():
    path = ROOT / "checks/preflight.json"
    if not path.exists():
        return False
    result = json_read(path)
    return result.get("status") == "passed" and result.get("source_hashes") == protocol_hashes()


def preflight():
    """Explicit user train/preflight only: discard one largest-scale updated model."""
    runner = engine()
    splits, rows, manifest = native.verify_prepared()
    runner.configure("cpu", 42)
    model = build_model(mode=MODE, seed=42, weights_path=MODEL_PATH)
    optimizer = runner.build_optimizer(model, make_config(MODE, manifest))
    by_id = {r["image_id"]: r for r in rows}
    ids = sorted(splits["train"], key=lambda i: by_id[i]["width"] * by_id[i]["height"], reverse=True)[:8]
    batch = next(iter(loader(ids, rows, torch.Generator().manual_seed(42),
                             training=True, seed=42, epoch=1, scale_override=SCALE_RANGE[1])))
    started = time.perf_counter()
    result = runner.train_epoch(model, [batch], optimizer=optimizer, device="cpu", progress=True,
                                description="Discarded preflight: scale 1.2x")
    report = dict(status="passed", checked_at=runner.now(), source_hashes=protocol_hashes(),
                  modes={MODE: dict(shape=list(batch["images"].shape), loss=result["loss"],
                                    scale_override=SCALE_RANGE[1], seconds=time.perf_counter() - started,
                                    learning_rates=[g["lr"] for g in optimizer.param_groups])})
    json_write(ROOT / "checks/preflight.json", report)
    print("Preflight passed; temporary model discarded. Actual run starts from original COCO again.", flush=True)
    return report
