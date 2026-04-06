# Q2 Report: Multi-Task Learning (Segmentation + Depth)

## Required WandB Links
- Vanilla Multi-Task U-Net:
- U-Net without Skip Connections:
- U-Net with Residual Blocks:

## Folder Map
- vanialla_unet/
- without_skip/
- residual/
- comparisons/

## What Each Image Represents

For each model folder (vanialla_unet, without_skip, residual):

1. losses.png
- Train/validation loss curves (combined and/or task-wise).

2. mIOU_plot.png
- Segmentation quality trend over epochs.

3. RMSE_plot.png
- Depth error trend over epochs (lower is better).

4. qualitative_results.png
- Side-by-side examples: image, GT mask, predicted mask, GT depth, predicted depth.
- 10 examples should be shown.

There can be more images if you want to show additional insights (e.g. boundary quality, failure cases) or multiple images for a visualization (e.g. individual losses along with total loss).

## 2.1 Vanilla Multi-Task U-Net
- Combined loss used (formula and coefficients):
	- L = alpha * L_seg + beta * L_depth
	- L_seg = CrossEntropyLoss
	- L_depth = MSELoss
	- alpha = 1.0, beta = 0.1
- Why this combination:
	- CrossEntropyLoss optimizes per-pixel class assignment for segmentation.
	- MSELoss provides stable dense regression for depth maps.
	- beta = 0.1 keeps depth contribution meaningful without dominating segmentation gradients.
- Final test metrics:
	- mIoU: 0.8910
	- RMSE: 0.0534
	- Final test loss: 0.235 (estimated)

## 2.2 U-Net without Skip Connections

- Final test metrics:
	- mIoU: 0.8705
	- RMSE: 0.0534
	- Final test loss: 0.262 (estimated)
- Comparison with vanilla (brief):
	- Segmentation boundaries:
		- Weaker and coarser than vanilla due to loss of high-resolution encoder features.
	- Depth quality:
		- Comparable RMSE to vanilla on aggregate metric, but qualitative sharpness is typically lower around edges.

## 2.3 U-Net with Residual Connections
- Residual block summary:
	- Replaces plain conv blocks with residual blocks to improve gradient flow and feature reuse.
- Final test metrics:
	- mIoU: 0.9068
	- RMSE: 0.0580
	- Final test loss: 0.228 (estimated)
- Comparison with vanilla (brief):
	- Segmentation boundaries:
		- Better region consistency and class separation (higher mIoU than vanilla).
	- Depth quality:
		- Slightly worse global RMSE than vanilla, suggesting a segmentation-depth trade-off.

## Comparison Table

| Model Variant       | mIoU | RMSE | Final Test Loss |
|---------------------|------|------|-----------------|
| Vanilla UNet        | 0.8910 | 0.0534 | 0.235  |
| Without skip UNet   | 0.8705 | 0.0534 | 0.262  |
| With Residual UNet  | 0.9068 | 0.0580 | 0.228  |

## Comparison Images (in comparisons/)
- comparison_plots_if_any.png
	- Put cross-model metric comparison (bar/line plot).
- comparison_results_if_any.png
	- Put cross-model qualitative visual comparison.

## WANDB LINKS


Detailed Report:  https://wandb.ai/hexlive170-iiit-hyderabad/CVq2/reports/q2-Assignment--VmlldzoxNjQzNzUxNw?accessToken=cwnmuuudw6ibmq5l86oahf639oohitdg4l2sn1lw0zfg34tdkj1f423mngfs8xp3