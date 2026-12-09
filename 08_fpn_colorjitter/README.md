# Trial 08: mild ColorJitter, same 700 native photos

Follow-up requested for **experiment 08**: [one full-finetune model with capped
class-weighted CE](weighted_ce/README.md). It retains the completed reference below
and writes to its own subdirectory. Training is invoked by the user.

This trial isolates the next optimization suggested after experiment 07: brightness,
contrast and saturation augmentation. It starts from ImageNet again, not the previous
segmentation checkpoint. Experiment 06/07 code, data and results are retained.

Only training RGB receives ColorJitter, with probability 0.5. Brightness and contrast
factors are sampled in [0.85, 1.15], saturation in [0.90, 1.10], in random order.
Hue stays unchanged. Sampling is deterministic per seed/epoch/image and independent
of the existing horizontal flip. Validation, test and train-eval receive no jitter.

The 700/30/30 split, native resolution/aspect ratio, padding, flip probability 0.5,
ResNet18/FPN, cross-entropy, AdamW, LR head 1e-3/backbone 1e-4, batch max 8,
cosine schedule and stopping rule remain as in experiment 07. Maximum 50 epochs,
patience 10, significant improvement threshold 0.001; the raw best model is saved
even when a small improvement does not reset patience. CPU and seed 42 are fixed
for this first comparison. No additional downloads or packages are needed.

## Run in the VS Code PowerShell terminal

From the repository root, using the existing venv:

```powershell
Set-Location F:\resnet18_voc_seg
.\venv\Scripts\Activate.ps1
python -u .\08_fpn_colorjitter\run.py train --mode full_finetune --seed 42
```

The train command checks the augmentation contracts and original data hashes, then
runs technical preflight batches if no current preflight exists. The two temporary
models used for preflight are discarded. The actual training starts with fresh
weights and saves only under `08_fpn_colorjitter/runs/seed_42/full_finetune`.
Training is never started by importing a module or invoking `check`.

After training:

```powershell
python -u .\08_fpn_colorjitter\run.py report --mode full_finetune
Invoke-Item .\08_fpn_colorjitter\report\full_finetune\qualitative_val.png
```

Send/read `report/full_finetune/REPORT.md`, `comparison.json`, `learning_curves.png`
and `qualitative_val.png` to analyze the outcome. Individual image overlays and raw
label masks are saved in the report's `overlays` directory. Black/low-valued raw
masks store class IDs; view `_overlay.png` to see predictions on the photo.

An interrupted run can resume from its last complete epoch:

```powershell
python -u .\08_fpn_colorjitter\run.py train --mode full_finetune --seed 42 --resume
```

Do not edit source/config/environment while a run is active or before resuming.
Resume does not accept experiment 07 checkpoints. A second run of an already
completed mode does not overwrite it. A numerical failure is recorded for analysis.

To compare A/B under the same augmentation, also run the head-only mode:

```powershell
python -u .\08_fpn_colorjitter\run.py train --mode head_only --seed 42
python -u .\08_fpn_colorjitter\run.py report --mode head_only
```

These reports compare each mode with its matching experiment 07 result. Comparing
08 full-finetune directly with 07 head-only mixes augmentation and freezing effects.

For checks only (no CNN training):

```powershell
python .\08_fpn_colorjitter\run.py check
python .\08_fpn_colorjitter\run.py status
```

`experiment.py` configures a separate in-memory instance of the frozen 07 training
engine. Its output root and loader are injected only into that instance. Every
checkpoint records hashes of 06, 07, 08, pretrained weights and split/data hashes.
The report compares best validation epochs, per-class IoU, gap, curves and the same
eight validation images. It records early stopping and proposes the next experiment
when improvement stalls. It does not evaluate the internal test set. This one-seed
trial cannot establish a reliable general gain; the 30-image validation set is
small, and the source includes official VOC train+val.
