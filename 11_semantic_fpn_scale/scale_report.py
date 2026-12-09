"""Compare only matching 09B/11B, replaying the original validation batch geometry."""
import importlib.util

from scale_experiment import ROOT, PARENT, MODE, protocol_hashes, reference, validate_comparison_configs
from semantic_data import native, loader, VOC
from semantic_model import build_model
import semantic_report as parent_report
import numpy as np
from PIL import Image
import torch
from fpn_experiment.io import json_read, json_write
from fpn_experiment.metrics import SegmentationMetrics, cross_entropy_sum
from fpn_experiment.runtime import configure
from fpn_experiment.data import remap_mask
from fpn_experiment.visuals import _plt, overlay, NAMES


def sofa_scores(confusion):
    cm = torch.as_tensor(confusion, dtype=torch.int64)
    tp = int(cm[5, 5])
    fp = int(cm[:, 5].sum()) - tp
    fn = int(cm[5, :].sum()) - tp
    return dict(tp=tp, fp=fp, fn=fn,
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None,
                iou=tp / (tp + fp + fn) if tp + fp + fn else None)


@torch.no_grad()
def validation_predictions(model, batches, *, description):
    from tqdm import tqdm
    model.eval()
    meter = SegmentationMetrics()
    predictions, per_image = {}, []
    loss_sum, pixels = 0.0, 0
    for batch in tqdm(batches, desc=description, unit="batch", leave=False):
        logits = model(batch["images"])
        for image_id, low, target, (h, w) in zip(
                batch["image_ids"], logits, batch["native_targets"], batch["sizes"]):
            if image_id in predictions:
                raise ValueError("Validation image evaluated twice")
            native_logits = low[:, :h, :w]
            if tuple(native_logits.shape[-2:]) != tuple(target.shape) or not torch.isfinite(native_logits).all():
                raise ValueError("Invalid native validation logits")
            loss, count = cross_entropy_sum(native_logits, target)
            loss_sum += float(loss.item())
            pixels += count
            prediction = native_logits.argmax(0)
            meter.update(prediction, target)
            predictions[image_id] = prediction.cpu().numpy().astype(np.uint8)
            image_meter = SegmentationMetrics()
            image_meter.update(prediction, target)
            per_image.append(dict(image_id=image_id, **sofa_scores(image_meter.confusion)))
    metrics = meter.compute()
    if not metrics["valid"] or not pixels:
        raise ValueError("Invalid seven-class validation metrics")
    metrics.update(loss=loss_sum / pixels, valid_pixels=pixels)
    return dict(metrics=metrics, confusion=meter.confusion.tolist(), predictions=predictions,
                sofa=sofa_scores(meter.confusion), sofa_per_image=per_image)


def assert_replay(result, run):
    best = run["best"]
    if (abs(result["metrics"]["miou"] - best["val_miou"]) > 1e-8
            or abs(result["metrics"]["loss"] - best["val_loss"]) > 1e-5):
        raise ValueError("Validation replay differs from saved best epoch; check checkpoint/config/batch geometry")


def save_panels(ids, baseline, current, output, filename):
    if not ids:
        return
    plt = _plt()
    figure, axes = plt.subplots(len(ids), 4, figsize=(16, 3 * len(ids)), squeeze=False)
    for row, image_id in enumerate(ids):
        with Image.open(VOC / "JPEGImages" / f"{image_id}.jpg") as source:
            image = source.convert("RGB")
        with Image.open(VOC / "SegmentationClass" / f"{image_id}.png") as source:
            target = remap_mask(np.array(source))
        predicted = current["predictions"][image_id]
        painted = overlay(image, predicted)
        panels = [("Original", np.asarray(image)), ("GT (magenta: ignored)", overlay(image, target)),
                  ("09B backbone LR 1e-4", overlay(image, baseline["predictions"][image_id])),
                  ("11B train scale 0.8-1.2", painted)]
        for axis, (label, panel) in zip(axes[row], panels):
            axis.imshow(panel)
            axis.set_title(f"{label}\n{image_id}", fontsize=8)
            axis.axis("off")
        destination = output / "overlays"
        destination.mkdir(parents=True, exist_ok=True)
        Image.fromarray(painted).save(destination / f"{image_id}_overlay.png")
        Image.fromarray(predicted).save(destination / f"{image_id}_mask.png")
    figure.tight_layout()
    figure.savefig(output / filename, dpi=120)
    plt.close(figure)


def recommendations(previous, current):
    delta = current["val_miou"] - previous["val_miou"]
    if delta > 0:
        lines = ["Paired scale augmentation improved best validation mIoU for seed 42; retain as a candidate, with confirmation needed."]
    else:
        lines = ["Paired scale augmentation did not improve best validation mIoU; retain the initial 09B configuration as the reference."]
    lines.append("Compare sofa precision/recall and the fixed sofa panels; improving one class or reducing the train-val gap alone does not establish an overall gain.")
    if current["stop_reason"] == "early_stopping":
        lines.append("Stopped after 10 epochs without a significant gain above 0.001. Increasing the epoch limit alone is not the next proposed experiment.")
    lines.append("If sofa misses and chair confusion remain, consider a separate mixed seven-class fine-tuning trial with controlled oversampling of sofa-positive TRAIN images. Do not merge a binary sofa mask by unconditional overwrite, or train on validation/test images.")
    lines.append("If training becomes numerically unstable, return to the initial 09B configuration before a separate experiment; preserve failed artifacts.")
    lines.append("Only one seed and 30 validation images, including six sofa images; no statistical significance or test improvement is claimed.")
    return lines


def render():
    configure("cpu", 42)
    splits, rows, manifest = native.verify_prepared()
    hashes = protocol_hashes()
    previous_run = parent_report.read_run(PARENT, MODE)
    current_run = parent_report.read_run(ROOT, MODE)
    validate_comparison_configs(previous_run["config"], current_run["config"])
    previous_model, previous_sha = parent_report.load_run_model(
        previous_run, MODE, PARENT, manifest, build_model, reference.protocol_hashes())
    current_model, current_sha = parent_report.load_run_model(
        current_run, MODE, ROOT, manifest, build_model, hashes)
    previous = validation_predictions(previous_model,
        loader(splits["val"], rows, torch.Generator().manual_seed(42)), description="Replay 09B validation")
    current = validation_predictions(current_model,
        loader(splits["val"], rows, torch.Generator().manual_seed(42)), description="Replay 11B validation")
    if set(previous["predictions"]) != set(splits["val"]) or set(current["predictions"]) != set(splits["val"]):
        raise ValueError("Validation replay did not cover the exact split")
    assert_replay(previous, previous_run)
    assert_replay(current, current_run)
    output = ROOT / "report" / MODE
    output.mkdir(parents=True, exist_ok=True)
    previous_summary, current_summary = parent_report.summarize(previous_run), parent_report.summarize(current_run)
    advice = recommendations(previous_summary, current_summary)
    by_id = {r["image_id"]: r for r in rows}
    sofa_ids = [image_id for image_id in splits["val"] if by_id[image_id]["pixels"][5] > 0]
    json_write(output / "comparison.json", dict(
        mode=MODE, seed=42, baseline_09=previous_summary, scale_11=current_summary,
        delta_val_miou=current_summary["val_miou"] - previous_summary["val_miou"],
        delta_sofa_iou=current_summary["val_iou"][5] - previous_summary["val_iou"][5],
        source_hashes=hashes, split_hashes=manifest["split_hashes"],
        checkpoint_sha256=current_sha, baseline_checkpoint_sha256=previous_sha,
        qualitative_ids=splits["val"][:8], sofa_ids=sofa_ids,
        validation_replay_matches_history=True, test_evaluated=False, recommendations=advice))
    json_write(output / "sofa_diagnostics.json", dict(
        split="validation", labels=NAMES, confusion_rows="ground truth", confusion_columns="prediction",
        baseline_09={k: v for k, v in previous.items() if k != "predictions"},
        scale_11={k: v for k, v in current.items() if k != "predictions"},
        sofa_ids=sofa_ids, test_evaluated=False))
    save_panels(splits["val"][:8], previous, current, output, "qualitative_val.png")
    save_panels(sofa_ids, previous, current, output, "sofa_val.png")
    plt = _plt()
    figure, axes = plt.subplots(1, 3, figsize=(16, 4))
    for label, run in (("09B backbone 1e-4", previous_run), ("11B scale 0.8-1.2", current_run)):
        history = run["history"]
        x = [r["epoch"] for r in history]
        axes[0].plot(x, [r["val_miou"] for r in history], label=label + " val")
        axes[0].plot(x, [r["train_eval_miou"] for r in history], "--", alpha=.5, label=label + " train")
        axes[1].plot(x, [r["val_loss"] for r in history], label=label)
        axes[2].plot(x, [r["train_val_gap"] for r in history], label=label)
    for axis, title in zip(axes, ("mIoU", "Validation loss", "Train-validation gap")):
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.legend(fontsize=7)
        axis.grid(alpha=.2)
    figure.tight_layout()
    figure.savefig(output / "learning_curves.png", dpi=140)
    plt.close(figure)
    lines = ["# Train scale augmentation / Semantic FPN R50 COCO / full-finetune / seed 42", "",
             "Single-factor comparison against completed 09B: add train-only paired relative scale U(0.8,1.2), no crop. Backbone LR is restored to 1e-4; head LR remains 1e-3. Both use fresh original COCO initialization and the same new classifier seed, not the fine-tuned 09 checkpoint.", "",
             "Same 700 source photos, 30 validation IDs, ColorJitter, loss, optimizer, scheduler and stopping rule. Train photos/masks are resized together; evaluation remains at native size. Internal test is not evaluated by this report.", "",
             "| Metric | 09B | 11B |", "| --- | --- | --- |",
             f"| Best val mIoU | {previous_summary['val_miou'] * 100:.2f}% | {current_summary['val_miou'] * 100:.2f}% |",
             f"| Train-val gap at best | {previous_summary['gap']:.4f} | {current_summary['gap']:.4f} |",
             f"| Val loss at best | {previous_summary['val_loss']:.4f} | {current_summary['val_loss']:.4f} |",
             f"| Best epoch | {previous_summary['best_epoch']} | {current_summary['best_epoch']} |", "",
             f"Validation change: {(current_summary['val_miou'] - previous_summary['val_miou']) * 100:+.2f} percentage points. Stop: {current_summary['stop_reason']} after {current_summary['epochs']} epochs.", "",
             "| Class | 09 IoU | 10 IoU | Delta (pp) |", "| --- | --- | --- | --- |"]
    for name, before, after in zip(NAMES, previous_summary["val_iou"], current_summary["val_iou"]):
        lines.append(f"| {name} | {before * 100:.2f}% | {after * 100:.2f}% | {(after - before) * 100:+.2f} |")
    lines += ["", "## Interpretation and next experiment", ""] + [f"- {line}" for line in advice]
    lines += ["", "Prediction panels reuse the complete validation batch geometry from evaluation. This matters because GroupNorm depends on the padded spatial extent; evaluating selected images in smaller independent batches can change predictions.", "",
              "Sofa diagnostics include the full 7x7 confusion matrix, class precision/recall and per-image TP/FP/FN. Best model selection uses global seven-class validation mIoU, not the best individual sofa score.", "",
              "The source includes official VOC train+val; results are internal validation, not an official VOC benchmark.", "",
              "![Learning curves](learning_curves.png)", "", "![Same eight validation images](qualitative_val.png)", "",
              "![All validation images containing sofa](sofa_val.png)", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"09B -> 11B validation mIoU: {previous_summary['val_miou']:.4f} -> {current_summary['val_miou']:.4f}", flush=True)
    print(f"Report: {output / 'REPORT.md'}", flush=True)


def final_test():
    # A separate instance prevents changing any globals in the frozen report module.
    spec = importlib.util.spec_from_file_location("_scale_final_test", PARENT / "semantic_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT, module.MODES, module.protocol_hashes = ROOT, (MODE,), protocol_hashes
    return module.final_test((MODE,))
