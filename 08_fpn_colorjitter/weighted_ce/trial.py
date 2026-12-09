"""One isolated follow-up to 08: capped train-only class-weighted CE."""
import hashlib
import importlib.util
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
if str(PARENT) not in sys.path:
    sys.path.append(str(PARENT))

import color_data
import experiment as color_experiment
import expanded_train as reference
import torch
from torch.nn import functional as F
from fpn_experiment.io import json_read, json_write
from fpn_experiment.training import _finite, _progress
from fpn_experiment.runtime import configure, environment

MODE = "full_finetune"
SEED = 42
CAP = 3.0
_ENGINE = None


def set_assets(voc_root=None, weights=None):
    """Override runtime paths without editing any frozen parent source."""
    if voc_root is not None:
        color_data.VOC = color_data.native.VOC = Path(voc_root).resolve()
    if weights is not None:
        color_data.native.WEIGHTS = Path(weights).resolve()


def class_weights(pixel_counts):
    """sqrt(median frequency / frequency), bounded to [1/3, 3]."""
    if len(pixel_counts) != 7 or any(not math.isfinite(n) or n <= 0 for n in pixel_counts):
        raise ValueError("Require seven positive finite TRAIN pixel counts")
    median = sorted(pixel_counts)[3]
    return [min(CAP, max(1 / CAP, math.sqrt(median / n))) for n in pixel_counts]


def weights_from_training(splits, rows, manifest):
    by_id = {row["image_id"]: row for row in rows}
    counts = [sum(by_id[i]["pixels"][c] for i in splits["train"]) for c in range(7)]
    if counts != manifest["stats"]["train"]["pixel_counts"]:
        raise ValueError("Training pixel counts disagree with prepared manifest")
    return class_weights(counts)


def protocol_hashes():
    # This verifies the frozen 06/07 code and pretrained checkpoint as well.
    hashes = color_experiment.protocol_hashes()
    lock = json_read(PARENT / "experiment.lock.json")["source_hashes"]
    if any(hashes[k] != lock[k] for k in hashes):
        raise ValueError("Frozen experiment 08 source changed")
    hashes["weighted_code"] = hashlib.sha256(b"".join(
        p.name.encode() + p.read_bytes() for p in sorted(ROOT.glob("*.py")))).hexdigest()
    return hashes


def make_config(mode, manifest):
    if mode != MODE:
        raise ValueError("This pilot runs only full_finetune, seed 42")
    cfg = color_experiment.make_config(mode, manifest)
    cfg.update(protocol="native_colorjitter_weighted_ce_v1",
               training_loss="capped square-root inverse-frequency cross-entropy",
               class_weights=class_weights(manifest["stats"]["train"]["pixel_counts"]),
               class_weight_source="fixed TRAIN remapped pixel counts only; void excluded",
               class_weight_bounds=[1 / CAP, CAP],
               loss_normalization="sum(weighted pixel CE) / sum(valid target weights)",
               evaluation_loss="unweighted cross-entropy per valid pixel")
    return cfg


def weighted_loss_sum(logits, target, weights):
    # Match the frozen strict-determinism CPU fallback if used on CUDA.
    if logits.is_cuda and torch.are_deterministic_algorithms_enabled():
        logits, target = logits.cpu(), target.cpu()
    weights = torch.as_tensor(weights, dtype=logits.dtype, device=logits.device)
    keep = target != 255
    if not keep.any().item():
        raise ValueError("All-void batch must be corrected by the data pipeline")
    mass = weights[target[keep]].sum()
    loss = F.cross_entropy(logits, target, weight=weights, ignore_index=255, reduction="sum")
    return loss, mass


def train_epoch(model, batches, *, optimizer, device, weights,
                progress=False, description="Train weighted CE"):
    model.train()
    total_loss, total_mass, total_pixels = 0.0, 0.0, 0
    iterator = _progress(batches, progress, description)
    for batch in iterator:
        images = batch["images"].to(device=device, dtype=torch.float32)
        target = batch["targets"].to(device=device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        loss_sum, mass = weighted_loss_sum(model(images), target, weights)
        loss = loss_sum / mass
        _finite([loss], "weighted loss")
        loss.backward()
        _finite((p.grad for p in model.parameters() if p.grad is not None), "gradient")
        optimizer.step()
        _finite(model.parameters(), "parameter")
        total_loss += float(loss_sum.detach())
        total_mass += float(mass)
        total_pixels += int((target != 255).sum())
        if progress:
            iterator.set_postfix(loss=f"{total_loss / total_mass:.4f}")
    if not total_pixels:
        raise ValueError("Empty training dataset")
    return dict(loss=total_loss / total_mass, valid_pixels=total_pixels, fallbacks=0)


def engine():
    global _ENGINE
    if _ENGINE is None:
        protocol_hashes()
        spec = importlib.util.spec_from_file_location(
            "_weighted_ce_training_engine", color_data.PARENT / "expanded_train.py")
        instance = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(instance)
        instance.ROOT = ROOT
        instance.WEIGHTS = color_data.native.WEIGHTS
        instance.loader = color_data.loader
        instance.make_config = make_config
        instance.protocol_hashes = protocol_hashes
        splits, rows, manifest = color_data.native.verify_prepared()
        weights = weights_from_training(splits, rows, manifest)

        def weighted_train(model, batches, **kwargs):
            return train_epoch(model, batches, weights=weights, **kwargs)

        instance.train_epoch = weighted_train
        _ENGINE = instance
    return _ENGINE


def preflight_is_current():
    path = ROOT / "checks/preflight.json"
    if not path.exists():
        return False
    report = json_read(path)
    return (report.get("status") == "passed"
            and report.get("source_hashes") == protocol_hashes()
            and report.get("environment") == environment("cpu"))


def preflight():
    configure("cpu", SEED)
    runner = engine()
    splits, rows, manifest = color_data.native.verify_prepared()
    cfg = make_config(MODE, manifest)
    by_id = {r["image_id"]: r for r in rows}
    ids = sorted(splits["train"], key=lambda i: by_id[i]["width"] * by_id[i]["height"],
                 reverse=True)[:8]
    model = runner.build_model(mode=MODE, seed=SEED, weights_path=runner.WEIGHTS)
    optimizer = runner.build_optimizer(model, cfg)
    generator = torch.Generator().manual_seed(SEED)
    batch = next(iter(runner.loader(ids, rows, generator, training=True, epoch=1)))
    started = time.perf_counter()
    result = runner.train_epoch(model, [batch], optimizer=optimizer, device="cpu",
                                progress=True, description="Preflight full_finetune only")
    report = dict(status="passed", checked_at=runner.now(), source_hashes=protocol_hashes(),
                  environment=cfg["environment"], mode=MODE, seed=SEED,
                  shape=list(batch["images"].shape), loss=result["loss"],
                  seconds=time.perf_counter() - started, class_weights=cfg["class_weights"])
    json_write(ROOT / "checks/preflight.json", report)
    print(f"Single-mode preflight passed: {report['shape']}, {report['seconds']:.1f}s")
    return report
