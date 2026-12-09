"""A single-factor trial: lower only backbone LR, preserving the frozen 09 pipeline."""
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
from semantic_data import native, loader
from semantic_model import build_model
from download_assets import MODEL_PATH
from fpn_experiment.io import json_read, json_write

BACKBONE_LR = 3e-5
MODE = "full_finetune"
_ENGINE = None


def protocol_hashes():
    hashes = reference.protocol_hashes()
    locked = json_read(PARENT / "experiment.lock.json")["source_hashes"]
    if any(locked.get(key) != value for key, value in hashes.items()):
        raise ValueError("Frozen experiment 09 source/weights differ from its lock")
    hashes["low_lr_code"] = hashlib.sha256(b"".join(
        p.name.encode() + p.read_bytes() for p in sorted(ROOT.glob("*.py")))).hexdigest()
    return hashes


def make_config(mode, manifest):
    if mode != MODE:
        raise ValueError("Experiment 10 tests backbone LR in full_finetune only")
    config = reference.make_config(mode, manifest)
    config.update(backbone_lr=BACKBONE_LR, protocol="semantic_fpn_r50_coco_low_backbone_lr_v1")
    return config


def validate_comparison_configs(before, after):
    if before.get("mode") != MODE or after.get("mode") != MODE:
        raise ValueError("Compare matching full_finetune runs only")
    if before.get("backbone_lr") != 1e-4 or after.get("backbone_lr") != BACKBONE_LR:
        raise ValueError("Expected backbone LR comparison: 1e-4 versus 3e-5")
    allowed = {"backbone_lr", "protocol"}
    if {k: v for k, v in before.items() if k not in allowed} != {
            k: v for k, v in after.items() if k not in allowed}:
        raise ValueError("Unexpected change beyond backbone LR/protocol; preserve the reference environment/config")


def engine():
    global _ENGINE
    if _ENGINE is None:
        protocol_hashes()
        spec = importlib.util.spec_from_file_location("_low_lr_training_engine", reference.NATIVE_ROOT / "expanded_train.py")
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
    """Only called by the user's explicit train/preflight command, never by check."""
    runner = engine()
    splits, rows, manifest = native.verify_prepared()
    runner.configure("cpu", 42)
    model = build_model(mode=MODE, seed=42, weights_path=MODEL_PATH)
    optimizer = runner.build_optimizer(model, make_config(MODE, manifest))
    by_id = {r["image_id"]: r for r in rows}
    ids = sorted(splits["train"], key=lambda i: by_id[i]["width"] * by_id[i]["height"], reverse=True)[:8]
    batch = next(iter(loader(ids, rows, torch.Generator().manual_seed(42))))
    started = time.perf_counter()
    result = runner.train_epoch(model, [batch], optimizer=optimizer, device="cpu", progress=True,
                                description="Discarded preflight: low backbone LR")
    report = dict(status="passed", checked_at=runner.now(), source_hashes=protocol_hashes(),
                  modes={MODE: dict(shape=list(batch["images"].shape), loss=result["loss"],
                                    seconds=time.perf_counter() - started,
                                    learning_rates=[g["lr"] for g in optimizer.param_groups])})
    json_write(ROOT / "checks/preflight.json", report)
    print("Preflight passed; temporary updated model discarded. Actual run starts from COCO again.", flush=True)
    return report
