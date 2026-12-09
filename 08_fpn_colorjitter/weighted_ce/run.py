"""Explicit entry point: a single ResNet18/FPN full-finetune pilot under 08."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "preflight", "train", "report", "status"))
    parser.add_argument("--voc-root", type=Path, help="Directory containing JPEGImages and SegmentationClass")
    parser.add_argument("--weights", type=Path, help="Original resnet18-f37072fd.pth")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.command == "check":
        return subprocess.call([sys.executable, "-m", "unittest", "discover",
                                "-s", str(ROOT / "checks"), "-v"])
    if args.command == "status":
        path = ROOT / "runs/seed_42/full_finetune/status.json"
        print(path.read_text(encoding="utf-8") if path.exists() else "full_finetune: not_started")
        return 0
    import trial
    trial.torch.set_num_threads(args.threads)
    trial.configure("cpu", trial.SEED)
    trial.set_assets(args.voc_root, args.weights)
    if args.command == "report":
        from report import render
        render()
        return 0
    # Verify all original files; never regenerate splits or select using val/test.
    trial.color_data.native.verify_prepared()
    if args.command == "preflight":
        trial.preflight()
        return 0
    check = main(["check"])
    if check:
        return check
    if not trial.preflight_is_current():
        trial.preflight()
    print("08 weighted CE: one full_finetune model, seed 42, fresh ImageNet initialization.", flush=True)
    trial.engine().fit(trial.MODE, resume=args.resume)
    from report import render
    render()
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
