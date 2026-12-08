# Mild ColorJitter / full_finetune / seed 42

Same 700 native training photos and 30 validation photos as experiment 07. Internal test remains unused. The source includes official VOC train+val, so these are internal validation results.

| Metric | 07 flip only | 08 ColorJitter |
| --- | --- | --- |
| Best val mIoU | 55.92% | 58.53% |
| Train-val gap at best epoch | 0.3559 | 0.3016 |
| Best epoch | 15 | 14 |

Validation change: +2.61 percentage points. Stop: early_stopping after 24 epochs.

Fresh ImageNet initialization; same FPN, optimizer, LR, batch order, masks and geometry. Only training RGB receives ColorJitter with probability 0.5: brightness/contrast factors 0.85-1.15 and saturation 0.90-1.10; hue unchanged. Validation and train-eval receive no augmentation.

| Class | 07 IoU | 08 IoU | Delta (pp) |
| --- | --- | --- | --- |
| Background | 85.80% | 86.67% | +0.87 |
| Bottle | 68.77% | 75.07% | +6.30 |
| Chair | 21.50% | 31.51% | +10.00 |
| Dining table | 69.48% | 65.40% | -4.09 |
| Potted plant | 61.13% | 62.32% | +1.19 |
| Sofa | 20.93% | 24.51% | +3.58 |
| TV/Monitor | 63.85% | 64.23% | +0.38 |

## Interpretation and next experiment

- ColorJitter improved validation mIoU for this seed. Confirm the result with paired seeds 43/44 before treating it as a general gain.
- Train-validation gap changed by -5.43 percentage points; a smaller gap alone is insufficient if validation mIoU decreases.
- Training stopped because significant validation gains did not exceed 0.001 for 10 epochs. Raising the epoch limit alone is not the next experiment.
- Inspect chair/sofa IoU and the same validation overlays. Next, test capped class-weighted cross-entropy as a separate change; if unstable, restore the reference configuration before testing backbone LR 3e-5. Do not combine these changes in one trial.

Only one seed and 30 validation images: results need confirmation. Additional A/B runs must apply the same treatment to both modes before comparing the treatment's effect across modes.

![Curves](learning_curves.png)

![Validation overlays](qualitative_val.png)
