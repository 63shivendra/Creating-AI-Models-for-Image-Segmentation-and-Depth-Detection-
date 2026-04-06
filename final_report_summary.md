# Multi-Task Learning Report (CVq2)

## Quantitative Comparison

| Metric | Vanilla U-Net | No-Skip U-Net | Residual U-Net |
|--------|---------------|---------------|----------------|
| Test mIoU | 0.8910 | 0.8705 | 0.9068 |
| Test RMSE | 0.0534 | 0.0534 | 0.0580 |

## Combined Loss

L = alpha * L_seg + beta * L_depth

- L_seg = CrossEntropyLoss
- L_depth = MSELoss
- alpha = 1.0
- beta = 0.1

## W&B Links

- Project Dashboard: https://wandb.ai/hexlive170-iiit-hyderabad/CVq2
- Vanilla Run: https://wandb.ai/hexlive170-iiit-hyderabad/CVq2/runs/vpka3km1
- No-Skip Run: https://wandb.ai/hexlive170-iiit-hyderabad/CVq2/runs/aweudwud
- Residual Run: https://wandb.ai/hexlive170-iiit-hyderabad/CVq2/runs/fexsazef

## Generated Files

- model_comparison.csv
- training_history_all_models.png
- individual_task_losses_all_models.png
- visualizations_vanilla-unet.png
- visualizations_noskip-unet.png
- visualizations_residual-unet.png
