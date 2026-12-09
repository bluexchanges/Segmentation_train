"""Read-only model evaluation; never train or modify frozen experiment sources.

iIoU follows Cityscapes' pixel-level, instance-normalized definition, adapted to
the six VOC object classes. Mean instance areas are estimated from TRAIN only.
This is neither instance-mask AP nor an official Cityscapes/VOC benchmark score.
"""
import gc
import hashlib
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "10_semantic_fpn_low_lr"))
import low_lr_report as helper
import low_lr_experiment as trial
import numpy as np
from PIL import Image
import torch
from fpn_experiment.data import remap_mask
from fpn_experiment.io import sha256

CLASSES = range(1, 7)


def object_regions(target, instances):
    if target.shape != instances.shape:
        raise ValueError("Semantic/instance mask dimensions differ")
    foreground = (target > 0) & (target < 7)
    if np.any(foreground & ((instances == 0) | (instances == 255))):
        raise ValueError("Foreground pixels without ground-truth instance ID")
    for instance_id in np.unique(instances[foreground]):
        region = (instances == instance_id) & (target != 255)
        labels = np.unique(target[region])
        if len(labels) != 1 or int(labels[0]) not in CLASSES:
            raise ValueError("Instance contains inconsistent semantic classes")
        yield int(labels[0]), region


def read_masks(image_id):
    paths = [helper.VOC / kind / f"{image_id}.png" for kind in ("SegmentationClass", "SegmentationObject")]
    arrays = []
    for path in paths:
        with Image.open(path) as source:
            arrays.append(np.array(source))
    return remap_mask(arrays[0]), arrays[1], paths[1]


def train_instance_statistics(ids):
    areas, counts = np.zeros(7, dtype=np.int64), np.zeros(7, dtype=np.int64)
    digest = hashlib.sha256()
    for image_id in ids:
        target, instances, path = read_masks(image_id)
        digest.update(json.dumps([image_id, sha256(path)]).encode())
        for label, region in object_regions(target, instances):
            areas[label] += int(region.sum())
            counts[label] += 1
    if np.any(counts[1:] == 0):
        raise ValueError("A foreground class has no TRAIN instances")
    average = np.divide(areas, counts, out=np.zeros(7, dtype=float), where=counts > 0)
    return dict(instance_counts=counts.tolist(), pixel_counts=areas.tolist(),
                average_area=average.tolist(), instance_mask_digest=digest.hexdigest())


def normalized_counts(prediction, target, instances, average_area):
    if prediction.shape != target.shape:
        raise ValueError("Prediction/mask dimensions differ")
    itp, ifn, fp = np.zeros(7), np.zeros(7), np.zeros(7)
    valid = target != 255
    for label in CLASSES:
        fp[label] = np.sum(valid & (prediction == label) & (target != label))
    for label, region in object_regions(target, instances):
        area = int(region.sum())
        weight = average_area[label] / area
        correct = int(np.sum(prediction[region] == label))
        itp[label] += weight * correct
        ifn[label] += weight * (area - correct)
    return itp, ifn, fp


def frequency_weighted_iou(confusion):
    cm = np.asarray(confusion, dtype=float)
    support, tp = cm.sum(axis=1), np.diag(cm)
    unions = support + cm.sum(axis=0) - tp
    iou = np.divide(tp, unions, out=np.zeros_like(tp), where=unions > 0)
    return float(np.sum(support * iou) / support.sum())


def evaluate_instances(predictions, ids, averages):
    itp, ifn, fp = np.zeros(7), np.zeros(7), np.zeros(7)
    digest = hashlib.sha256()
    counts = np.zeros(7, dtype=int)
    for image_id in ids:
        target, instances, path = read_masks(image_id)
        digest.update(json.dumps([image_id, sha256(path)]).encode())
        increments = normalized_counts(predictions[image_id], target, instances, averages)
        itp += increments[0]
        ifn += increments[1]
        fp += increments[2]
        for label, _ in object_regions(target, instances):
            counts[label] += 1
    denom = itp[1:] + fp[1:] + ifn[1:]
    if np.any(denom <= 0):
        raise ValueError("Six-class iIoU undefined")
    scores = itp[1:] / denom
    return dict(mean_instance_normalized_iou=float(scores.mean()),
                class_iiou={helper.NAMES[i]: float(scores[i - 1]) for i in CLASSES},
                weighted_tp=itp[1:].tolist(), weighted_fn=ifn[1:].tolist(),
                unweighted_fp=fp[1:].tolist(), instance_counts=counts[1:].tolist(),
                validation_instance_mask_digest=digest.hexdigest())


def main():
    helper.configure("cpu", 42)
    splits, rows, manifest = trial.native.verify_prepared()
    stats = train_instance_statistics(splits["train"])
    results = dict(split="validation", seed=42, test_evaluated=False,
                   split_hashes=manifest["split_hashes"],
                   training_instance_statistics=stats,
                   definitions=dict(fwiou="sum_c GT_pixel_frequency[c] * IoU[c]; all 7 classes; ignore 255",
                       iiou="Cityscapes-style iTP/(iTP+FP+iFN), mean over 6 foreground classes; no background",
                       instance_weight="mean TRAIN instance area of class / GT instance area; TP and FN weighted, FP unweighted",
                       scope="Project-specific VOC adaptation; not mask AP or official benchmark iIoU"),
                   evaluator_sha256=sha256(Path(__file__)), runs={})
    for key, root, hashes in (("09B", trial.PARENT, trial.reference.protocol_hashes()),
                              ("10B", trial.ROOT, trial.protocol_hashes())):
        run = helper.parent_report.read_run(root, trial.MODE)
        model, checkpoint_sha = helper.parent_report.load_run_model(
            run, trial.MODE, root, manifest, helper.build_model, hashes)
        replay = helper.validation_predictions(model,
            helper.loader(splits["val"], rows, torch.Generator().manual_seed(42)), description=f"Evaluate {key}")
        helper.assert_replay(replay, run)
        if set(replay["predictions"]) != set(splits["val"]):
            raise ValueError("Incomplete validation predictions")
        iiou = evaluate_instances(replay["predictions"], splits["val"], stats["average_area"])
        results["runs"][key] = dict(best_epoch=run["best"]["epoch"], checkpoint_sha256=checkpoint_sha,
            miou=replay["metrics"]["miou"], fwiou=frequency_weighted_iou(replay["confusion"]),
            class_iou=replay["metrics"]["iou"], validation_replay_matches_history=True, **iiou)
        print(key, json.dumps(results["runs"][key]), flush=True)
        del model, replay
        gc.collect()
    destination = Path(__file__).with_name("validation_metrics.json")
    destination.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()
