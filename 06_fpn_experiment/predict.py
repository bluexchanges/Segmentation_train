"""Export visual predictions; no training and no mutation of the locked package."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def parser():
    result = argparse.ArgumentParser(description="View original, ground truth and predicted segmentation masks")
    result.add_argument("--mode", choices=("head_only", "full_finetune", "both"), default="both")
    result.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    result.add_argument("--split", choices=("val", "test"), default="val")
    result.add_argument("--device", default="cpu")
    result.add_argument("--count", type=int, default=8)
    result.add_argument("--output", type=Path)
    result.add_argument("--overlay-only", action="store_true",
                        help="Overlay existing exported masks on original images; no model is loaded")
    return result


def export_existing_overlays(args):
    import numpy as np
    from PIL import Image
    from fpn_experiment.io import json_read
    from fpn_experiment.visuals import overlay

    destination = (args.output or ROOT / "results/predictions" / f"seed_{args.seed}" / args.mode / args.split).resolve()
    metadata = json_read(destination / "metadata.json")
    modes = ("head_only", "full_finetune") if args.mode == "both" else (args.mode,)
    if (metadata["seed"] != args.seed or metadata["split"] != args.split
            or list(modes) != metadata["modes"]):
        raise ValueError("Existing prediction metadata does not match selected mode/seed/split")
    count = 0
    for mode in modes:
        cfg = json_read(ROOT / "runs" / f"seed_{args.seed}" / mode / "config.json")
        for image_id in metadata["image_ids"]:
            path = destination / mode / f"{image_id}_mask.png"
            with Image.open(path) as source:
                mask = np.array(source)
            with Image.open(Path(cfg["voc_root"]) / "JPEGImages" / f"{image_id}.jpg") as source:
                image = source.convert("RGB")
            if mask.ndim != 2 or mask.shape != (image.height, image.width):
                raise ValueError(f"Mask/original image dimensions differ: {path}")
            if not np.isin(mask, np.arange(7)).all():
                raise ValueError(f"Expected label IDs 0-6: {path}")
            Image.fromarray(overlay(image, mask)).save(destination / mode / f"{image_id}_overlay.png")
            count += 1
    print(f"Saved {count} image overlays from existing masks; no model loaded.", flush=True)
    print(f"Output: {destination}", flush=True)


def export(args):
    if not 1 <= args.count <= 30:
        raise ValueError("--count must be between 1 and 30")
    from fpn_experiment.io import json_read, json_write, sha256, source_hashes
    from fpn_experiment.config import MODES, SEEDS
    modes = MODES if args.mode == "both" else (args.mode,)
    if args.split == "test":
        for seed in SEEDS:
            for mode in MODES:
                path = ROOT / "runs" / f"seed_{seed}" / mode / "status.json"
                if not path.exists() or json_read(path)["status"] not in ("completed", "failed"):
                    raise ValueError("Finish all six attempts before viewing test predictions; use --split val for previews now")
    runs = {}
    for mode in modes:
        directory = ROOT / "runs" / f"seed_{args.seed}" / mode
        status = json_read(directory / "status.json")
        if status["status"] != "completed":
            raise ValueError(f"{mode}, seed {args.seed} is not completed")
        cfg = json_read(directory / "config.json")
        if cfg["mode"] != mode or cfg["seed"] != args.seed:
            raise ValueError("Checkpoint directory and config mode/seed differ")
        runs[mode] = (directory, cfg)
    first = runs[modes[0]][1]
    common = {k: v for k, v in first.items() if k not in ("mode", "seed")}
    for _, cfg in runs.values():
        if {k: v for k, v in cfg.items() if k not in ("mode", "seed")} != common:
            raise ValueError("Selected modes have different configurations")

    import numpy as np
    from PIL import Image
    import torch
    from tqdm import tqdm
    from fpn_experiment.checkpoint import read_checkpoint
    from fpn_experiment.data import remap_mask
    from fpn_experiment.metrics import restore_logits
    from fpn_experiment.model import build_model
    from fpn_experiment.runtime import configure
    from fpn_experiment.transforms import eval_transform
    from fpn_experiment.visuals import _plt, overlay, NAMES, COLORS
    from fpn_experiment.workflow import verify_prepared

    device = configure(args.device, args.seed)
    voc, split_dir, weights = (Path(first[k]) for k in ("voc_root", "split_dir", "weights_path"))
    splits, manifest = verify_prepared(voc, split_dir)
    hashes = source_hashes(split_dir, weights)
    hashes["data"] = manifest["selected_data_sha256"]
    models, checkpoints = {}, {}
    for mode, (directory, cfg) in runs.items():
        path = directory / "best.pt"
        payload = read_checkpoint(path)
        if payload["source_hashes"] != hashes or payload["config"] != cfg:
            raise ValueError("Code/data/config differs from the trained checkpoint")
        model = build_model(mode=mode, seed=args.seed, weights_path=weights).to(device)
        model.load_state_dict(payload["model"], strict=True)
        model.eval()
        models[mode] = model
        checkpoints[mode] = dict(path=str(path), sha256=sha256(path), best_epoch=payload["epoch"])
        print(f"Loaded {mode}, seed {args.seed}, best epoch {payload['epoch']}", flush=True)

    ids = splits[args.split][:args.count]
    destination = (args.output or ROOT / "results/predictions" / f"seed_{args.seed}" / args.mode / args.split).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    plt = _plt()
    from matplotlib.patches import Patch
    figure, axes = plt.subplots(len(ids), 2 + len(modes), figsize=(4 * (2 + len(modes)), 3 * len(ids)), squeeze=False)
    try:
        with torch.no_grad():
            for row, image_id in enumerate(tqdm(ids, desc="Export prediction images", unit="image")):
                with Image.open(voc / "JPEGImages" / f"{image_id}.jpg") as source:
                    image = source.convert("RGB")
                with Image.open(voc / "SegmentationClass" / f"{image_id}.png") as source:
                    target = remap_mask(np.array(source))
                item = eval_transform(image, Image.fromarray(target), image_id=image_id)
                panels = [np.asarray(image), overlay(image, target)]
                titles = [f"Original: {image_id}", "Ground truth (magenta = void)"]
                for mode, model in models.items():
                    logits = model(item["image"].unsqueeze(0).to(device))[0]
                    mask = restore_logits(logits, size=target.shape).argmax(0).cpu().numpy().astype(np.uint8)
                    mask_dir = destination / mode
                    mask_dir.mkdir(exist_ok=True)
                    Image.fromarray(mask).save(mask_dir / f"{image_id}_mask.png")
                    Image.fromarray(COLORS[mask]).save(mask_dir / f"{image_id}_color.png")
                    overlaid = overlay(image, mask)
                    Image.fromarray(overlaid).save(mask_dir / f"{image_id}_overlay.png")
                    panels.append(overlaid)
                    titles.append(f"{mode}: best epoch {checkpoints[mode]['best_epoch']}")
                for ax, panel, title in zip(axes[row], panels, titles):
                    ax.imshow(panel)
                    ax.set_title(title, fontsize=8)
                    ax.axis("off")
        figure.legend(handles=[Patch(color=COLORS[i] / 255, label=NAMES[i]) for i in range(1, 7)],
                      loc="lower center", ncol=3, fontsize=9)
        figure.suptitle(f"Seed {args.seed} | split={args.split} | first {len(ids)} saved IDs", fontsize=12)
        figure.tight_layout(rect=(0, 0.04, 1, 0.98))
        figure.savefig(destination / "predictions.png", dpi=120)
    finally:
        plt.close(figure)
    json_write(destination / "metadata.json", dict(
        created_at=datetime.now(timezone.utc).isoformat(), preview_only=True,
        seed=args.seed, split=args.split, modes=list(modes), device=device,
        image_ids=ids, selection="First saved split IDs; no ranking by prediction quality",
        checkpoints=checkpoints, source_hashes=hashes))
    print(f"Saved comparison image: {destination / 'predictions.png'}", flush=True)
    print(f"Saved raw masks (0-6), color masks and image overlays (*_overlay.png) under: {destination}", flush=True)
    print(f"Open in PowerShell: Invoke-Item '{destination / 'predictions.png'}'", flush=True)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.overlay_only:
            export_existing_overlays(args)
        else:
            export(args)
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
