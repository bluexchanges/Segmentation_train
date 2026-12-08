# Pilot 700 real photos / native geometry, seed 42

Validation-only comparison on the exact same 30 heldout IDs. The 30 internal test IDs were not used for training or model selection.
The new source uses official VOC train+val; this is NOT evaluation on the independent official VOC val benchmark.

| Mode | Old val mIoU | New val mIoU | Delta (pp) | Old gap | New gap | Best epoch |
| --- | --- | --- | --- | --- | --- | --- |
| head_only | 43.27% | 52.48% | +9.21 | 0.1813 | 0.1697 | 14 |
| full_finetune | 42.43% | 55.92% | +13.49 | 0.3697 | 0.3559 | 15 |

This is one paired seed. The combined data/geometry/augmentation change does not isolate the effect of increasing data alone.
No class weighting, LR tuning, BatchNorm freezing or backbone/head changes were applied.
Training starts again from ImageNet pretrained weights, not from the old segmentation checkpoint.
Native RGB/masks retain resolution and aspect ratio. Batch padding is removed before scoring.
Augmentation: flip 0.5 only; no random crop/scale. Padded mask pixels are ignored (255).

![Curves](learning_curves.png)

![Validation predictions](qualitative_val.png)
