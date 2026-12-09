"""User-invoked single-factor experiment; defaults to full-finetune, seed 42, CPU."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def check():
    result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "checks"), "-v"])
    if result.returncode:
        raise RuntimeError("Scale augmentation contract checks failed; training not started")


def train(*, resume=False):
    from scale_experiment import MODE, PARENT, native, engine, preflight, preflight_is_current, make_config, validate_comparison_configs
    from fpn_experiment.io import json_read
    folder = ROOT / "runs/seed_42" / MODE
    if resume and not (folder / "last.pt").exists():
        raise FileNotFoundError("No experiment 11 checkpoint exists for --resume")
    baseline = PARENT / "runs/seed_42" / MODE
    if json_read(baseline / "status.json")["status"] != "completed":
        raise ValueError("Reference 09B must finish before starting this comparison")
    _, _, manifest = native.verify_prepared()
    runner = engine()
    runner.configure("cpu", 42)
    validate_comparison_configs(json_read(baseline / "config.json"), make_config(MODE, manifest))
    check()
    if not preflight_is_current():
        preflight()
    print("Experiment 11: head LR=1e-3; backbone LR=1e-4 (restored 09B configuration).", flush=True)
    print("Same COCO initialization, classifier seed, 700 photos and stopping rule; train-only paired scale U(0.8,1.2).", flush=True)
    print("train/val/best in epoch logs are mIoU; loss is stored separately in history.json.", flush=True)
    runner.fit(MODE, resume=resume)
    print("Next: python .\\11_semantic_fpn_scale\\run.py report --mode full_finetune", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Semantic FPN R50 COCO: paired train scale 0.8-1.2; full_finetune; CPU")
    parser.add_argument("command", choices=("check", "preflight", "train", "report", "test", "status"))
    parser.add_argument("--mode", choices=("full_finetune",), default="full_finetune")
    parser.add_argument("--seed", type=int, choices=(42,), default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "check":
        check()
    elif args.command == "status":
        path = ROOT / "runs/seed_42/full_finetune/status.json"
        print(path.read_text(encoding="utf-8") if path.exists() else "full_finetune: not_started")
    elif args.command == "train":
        train(resume=args.resume)
    elif args.command == "preflight":
        check()
        from scale_experiment import preflight
        preflight()
    elif args.command == "report":
        from scale_report import render
        render()
    else:
        from scale_report import final_test
        final_test()
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1)
