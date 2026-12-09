"""Validation-only report against the retained 08 reference metadata."""
import math

import trial
import numpy as np
from PIL import Image
import torch
from fpn_experiment.checkpoint import read_checkpoint
from fpn_experiment.io import json_read, json_write, sha256
from fpn_experiment.visuals import _plt, overlay, NAMES


def compare(history, status, reference):
    best = next(row for row in history if row["epoch"] == status["best_epoch"])
    if not math.isclose(best["val_miou"], status["best_val_miou"], abs_tol=1e-12, rel_tol=0):
        raise ValueError("Best epoch/history/status disagree")
    baseline = reference["comparison"]
    return dict(baseline_val_miou=baseline["colorjitter_val_miou"],
                val_miou=best["val_miou"],
                delta_val_miou=best["val_miou"] - baseline["colorjitter_val_miou"],
                baseline_val_iou=baseline["val_iou"], val_iou=best["val_iou"],
                baseline_best_epoch=baseline["best_epoch"], best_epoch=best["epoch"],
                baseline_gap=baseline["colorjitter_gap"], train_val_gap=best["train_val_gap"],
                epochs=status["epoch"], stop_reason=status["stop_reason"])


def render():
    root = trial.ROOT
    folder = root / "runs/seed_42/full_finetune"
    status = json_read(folder / "status.json")
    if status["status"] != "completed":
        raise ValueError("Finish the single-model trial before reporting")
    history = json_read(folder / "history.json")
    cfg = json_read(folder / "config.json")
    lock = json_read(root / "experiment.lock.json")
    hashes = trial.protocol_hashes()
    if any(lock["source_hashes"].get(k) != v for k, v in hashes.items()):
        raise ValueError("Trial source changed after training")
    splits, _, manifest = trial.color_data.native.verify_prepared()
    if lock["source_hashes"]["data"] != manifest["selected_data_sha256"]:
        raise ValueError("Dataset differs from training lock")
    if cfg != trial.make_config(trial.MODE, manifest):
        raise ValueError("Report configuration differs from training")
    reference = json_read(trial.PARENT / "report/full_finetune/comparison.json")
    for name, digest in reference["source_hashes"].items():
        if hashes.get(name) != digest:
            raise ValueError("Reference 08 source differs")
    if reference["split_hashes"] != manifest["split_hashes"]:
        raise ValueError("Reference and trial splits differ")
    result = compare(history, status, reference)
    payload = read_checkpoint(folder / "best.pt")
    if (payload["epoch"] != result["best_epoch"] or payload["config"] != cfg
            or payload["source_hashes"] != lock["source_hashes"]):
        raise ValueError("Best checkpoint does not match the run")
    output = root / "report/full_finetune"
    output.mkdir(parents=True, exist_ok=True)
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    epochs = [row["epoch"] for row in history]
    for key in ("val_miou", "train_eval_miou"):
        axes[0].plot(epochs, [r[key] for r in history], label=key)
    axes[0].axhline(result["baseline_val_miou"], linestyle="--", label="08 reference best val")
    axes[0].set_title("mIoU")
    for key in ("train_eval_loss", "val_loss"):
        axes[1].plot(epochs, [r[key] for r in history], label=key)
    axes[1].set_title("Unweighted evaluation CE")
    axes[2].plot(epochs, [r["train_val_gap"] for r in history], label="train-val gap")
    axes[2].set_title("Train-validation gap")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=140)
    plt.close(fig)
    model = trial.reference.build_model(mode=trial.MODE, seed=42,
                                         weights_path=trial.color_data.native.WEIGHTS)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    ids = reference["qualitative_ids"]
    if not set(ids) <= set(splits["val"]):
        raise ValueError("Qualitative IDs must all be fixed validation IDs")
    fig, axes = plt.subplots(len(ids), 3, figsize=(12, 3 * len(ids)), squeeze=False)
    dest = output / "overlays"
    dest.mkdir(exist_ok=True)
    with torch.no_grad():
        for axes_row, image_id in zip(axes, ids):
            item = trial.color_data.ColorDataset([image_id], training=False)[0]
            batch = trial.color_data.native.collate_native([item])
            h, w = item["target"].shape
            prediction = model(batch["images"])[0, :, :h, :w].argmax(0).numpy().astype(np.uint8)
            with Image.open(trial.color_data.VOC / "JPEGImages" / f"{image_id}.jpg") as source:
                image = source.convert("RGB")
            painted = overlay(image, prediction)
            Image.fromarray(painted).save(dest / f"{image_id}_overlay.png")
            Image.fromarray(prediction).save(dest / f"{image_id}_mask.png")
            for ax, label, panel in zip(axes_row,
                    ("Original", "Ground truth", "08 weighted CE"),
                    (image, overlay(image, item["target"].numpy()), painted)):
                ax.imshow(panel)
                ax.set_title(f"{label}\n{image_id}", fontsize=8)
                ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "qualitative_val.png", dpi=120)
    plt.close(fig)
    json_write(output / "comparison.json", dict(comparison=result, config=cfg,
        source_hashes=lock["source_hashes"], split_hashes=manifest["split_hashes"],
        checkpoint_sha256=sha256(folder / "best.pt"), qualitative_ids=ids,
        baseline_metadata_sha256=sha256(trial.PARENT / "report/full_finetune/comparison.json"),
        test_evaluated=False))
    lines = ["# Bài 08: một model full-finetune với weighted CE", "",
        "ResNet18 + FPN, seed 42, 700 ảnh train / 30 validation cố định, kích thước gốc và ColorJitter giữ nguyên.",
        "Chỉ đổi loss lúc train; train-eval và validation dùng CE không trọng số, mIoU giữ nguyên. Không đánh giá test.", "",
        "| Chỉ số | 08 gốc | 08 weighted CE |", "| --- | --- | --- |",
        f"| Best validation mIoU | {result['baseline_val_miou']:.2%} | {result['val_miou']:.2%} |",
        f"| Best epoch | {result['baseline_best_epoch']} | {result['best_epoch']} |",
        f"| Train-val gap | {result['baseline_gap']:.4f} | {result['train_val_gap']:.4f} |", "",
        f"Chênh lệch: {result['delta_val_miou'] * 100:+.2f} điểm phần trăm. Dừng: {result['stop_reason']}, {result['epochs']} epoch.", "",
        "| Lớp | IoU 08 gốc | IoU weighted CE | Delta (pp) |", "| --- | --- | --- | --- |"]
    for name, before, after in zip(NAMES, result["baseline_val_iou"], result["val_iou"]):
        lines.append(f"| {name} | {before:.2%} | {after:.2%} | {(after-before)*100:+.2f} |")
    verdict = ("Weighted CE tăng validation mIoU ở seed này."
               if result["delta_val_miou"] > 0 else
               "Weighted CE chưa tăng validation mIoU; giữ cấu hình 08 gốc làm mốc.")
    lines += ["", verdict,
        "Đây là kết quả một seed trên 30 ảnh validation nội bộ; chưa đủ kết luận cải thiện tổng quát.",
        "Mốc 08 lấy từ metadata báo cáo đã lưu; môi trường máy hiện tại được ghi riêng trong config.", "",
        "![Learning curves](learning_curves.png)", "", "![Validation](qualitative_val.png)", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Validation mIoU: {result['val_miou']:.2%}; delta {result['delta_val_miou']*100:+.2f} pp")
    print(f"Report: {output / 'REPORT.md'}")
    return result
