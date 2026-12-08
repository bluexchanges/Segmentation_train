# Expanded pilot: 700 real photos, native resolution, paired seed 42

This is a NEW experiment. The original 06_fpn_experiment source, splits, checkpoints and metrics remain frozen.

At handoff, the user requested to run the experiment manually. The agent stopped the pilot: head_only has two completed epochs and full_finetune has not started. The checkpoint is preserved; no automatic resume is requested.

## Data and evaluation

- Use already downloaded VOC2012 Segmentation official train AND official val.
- Inventory found 397 eligible official-train photos and 375 eligible official-val photos.
- Preserve the exact original 30 internal validation and 30 internal test IDs; remove them and exact photo-content duplicates from every training candidate.
- Select up to 700 UNIQUE real training photos (not augmentation copies), retaining old train IDs where eligible.
- Original label mapping, 7 classes and void=255 remain unchanged.
- Because official VOC val contributes training photos, report results only on the INTERNAL heldouts, never as the independent official VOC val benchmark.
- Pilot selection/comparison uses validation. Test is not evaluated by pilot or report.
- Original 200-image experiment remains the baseline.

## Native input

RGB images and masks keep original H/W and aspect ratio, without stretching or resizing.
Horizontal flip p=0.5 is the only augmentation in this candidate; no crop or random scale.
Aspect-ratio buckets reduce excess batch padding; normalized image pad=0, target pad=255.
Both dimensions are padded to a multiple of 32. Evaluation crops padded logits back to each original H/W before loss/argmax.
FPN/ResNet18 structure, pretrained ImageNet weights, float32, batch at most 8, optimizer/LRs, scheduler and early stopping stay the same.
Both modes start fresh from ImageNet weights and identical head initialization for seed 42.

This pilot changes data AND geometry/augmentation together. It measures combined improvement, not a clean causal ablation of more data alone.
One seed is exploratory, not a replacement for the old three-seed conclusion.

## Commands

From F:\resnet18_voc_seg, with the existing venv:

~~~powershell
.\venv\Scripts\python.exe -u .\07_fpn_expanded\run.py pilot
.\venv\Scripts\python.exe .\07_fpn_expanded\run.py status
~~~

pilot runs checks, split preparation, a discarded preflight batch in each mode, both training jobs sequentially, and a validation report.
Resume an interrupted mode with:
~~~powershell
.\venv\Scripts\python.exe -u .\07_fpn_expanded\run.py train --mode head_only --resume
~~~

Then start the second mode and generate the comparison after both finish:
~~~powershell
.\venv\Scripts\python.exe -u .\07_fpn_expanded\run.py train --mode full_finetune
.\venv\Scripts\python.exe -u .\07_fpn_expanded\run.py report
~~~

Outputs: splits/prepared.json, runs/seed_42/<mode>/, report/comparison.json, REPORT.md, learning_curves.png and qualitative_val.png.
No training is launched by reading this file or by --help.
