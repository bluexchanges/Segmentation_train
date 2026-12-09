# Lower backbone LR / Semantic FPN R50 COCO / full-finetune / seed 42

Single-factor comparison against completed 09B: backbone initial LR 1e-4 -> 3e-5. Head LR remains 1e-3. Both use fresh original COCO initialization and the same new classifier seed, not the fine-tuned 09 checkpoint.

Same 700 native training photos, 30 validation IDs, ColorJitter, masks, loss, optimizer, scheduler and stopping rule. Internal test is not evaluated by this report.

| Metric | 09B | 10B |
| --- | --- | --- |
| Best val mIoU | 69.11% | 67.70% |
| Train-val gap at best | 0.2472 | 0.2209 |
| Val loss at best | 0.3730 | 0.3137 |
| Best epoch | 14 | 8 |

Validation change: -1.42 percentage points. Stop: early_stopping after 18 epochs.

| Class | 09 IoU | 10 IoU | Delta (pp) |
| --- | --- | --- | --- |
| Background | 91.13% | 91.57% | +0.44 |
| Bottle | 76.18% | 71.96% | -4.22 |
| Chair | 51.00% | 45.83% | -5.16 |
| Dining table | 80.87% | 77.54% | -3.33 |
| Potted plant | 79.81% | 77.36% | -2.45 |
| Sofa | 26.17% | 23.20% | -2.97 |
| TV/Monitor | 78.64% | 86.43% | +7.78 |

## Interpretation and next experiment

- The lower backbone LR did not improve best validation mIoU; retain the initial 09B configuration as the reference.
- Compare sofa precision/recall and the fixed sofa panels; improving one class or reducing the train-val gap alone does not establish an overall gain.
- Stopped after 10 epochs without a significant gain above 0.001. Increasing the epoch limit alone is not the next proposed experiment.
- If needed, test mild scale augmentation (0.8-1.2, preserving aspect ratio and paired masks) as a separate change. Restore the initial configuration if training becomes numerically unstable; keep failed artifacts for analysis.
- Only one seed and 30 validation images, including six sofa images; no statistical significance or test improvement is claimed.

Prediction panels reuse the complete validation batch geometry from evaluation. This matters because GroupNorm depends on the padded spatial extent; evaluating selected images in smaller independent batches can change predictions.

Sofa diagnostics include the full 7x7 confusion matrix, class precision/recall and per-image TP/FP/FN. Best model selection uses global seven-class validation mIoU, not the best individual sofa score.

The source includes official VOC train+val; results are internal validation, not an official VOC benchmark.

![Learning curves](learning_curves.png)

![Same eight validation images](qualitative_val.png)

![All validation images containing sofa](sofa_val.png)
