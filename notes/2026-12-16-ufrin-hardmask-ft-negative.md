# U-FRIN Hard-mask FT — rejected negative result

Date: 2026-12-16  
Base model: `results/ufrin/cpu_seed0/best.pt` (epoch 50)  
Fine-tune run: `results/ufrin/hardmask_ft_seed0`

## What was tested

- Start from the original best U-FRIN checkpoint, not from scratch.
- Fine-tune for 20 epochs with batch size 8, AdamW reinitialised, learning rate
  3e-5 with cosine decay to 3e-6, weight decay 1e-4, grad clip 1.0,
  beta-NLL 0.5 and Charbonnier 0.1.
- Training mask probabilities: cutoff 35 %, lakes 30 %, scan_lines 12 %,
  blobs 9 %, random_lines 7 %, dropped_pixels 7 %.
- Real cutoff masks were measured first: all official cutoff masks miss exactly
  the bottom 77 rows. The fine-tune therefore used the actual-centred cutoff
  distribution (60 % 77 rows, 20 % 65-76, 20 % 78-96), not the exploratory
  16-96 fallback.
- half of lake samples were required to have an interior depth greater than
  16 px.
- Fixed external validation masks were evaluated every two epochs.
- Checkpoint selection used
  `J_hard = 0.5 * cutoff_NRMSE + 0.5 * lakes_NRMSE`.

## Result

No fine-tuned checkpoint beat the original. The selected candidate was epoch 0
(the original checkpoint).

| epoch | J_hard | cutoff NRMSE | lakes NRMSE | other four NRMSE | overall NRMSE | CRPS |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.12753 | 0.14462 | 0.11044 | 0.04899 | 0.07517 | 0.04009 |
| 2 | 0.12850 | 0.14458 | 0.11241 | 0.04974 | 0.07599 | 0.04086 |
| 14 | 0.12841 | 0.14495 | 0.11188 | 0.05025 | 0.07630 | 0.04076 |
| 20 | 0.12871 | 0.14495 | 0.11248 | 0.05103 | 0.07692 | 0.04114 |

The best fine-tuned candidate (epoch 14) was about 0.7 % worse on `J_hard`.
Other-four NRMSE, overall NRMSE and CRPS were also worse. The predeclared
adoption criteria were not met.

The target self-supervised two-fold metrics are identical to the baseline
because the selected checkpoint is the original checkpoint:

- J_hard 0.09728
- overall NRMSE 0.05532
- CRPS 0.03010
- coverage_90 0.9165

## Decision

Rejected. Keep the original `results/ufrin/cpu_seed0/best.pt`. Do not submit
the fine-tuned checkpoint. The official U-FRIN hidden-test result remains the
original result.

**Conclusion:** under the current data, architecture, loss and fine-tune
configuration, increasing the sampling frequency of hard masks and lowering
the learning rate is not enough to improve mean reconstruction on cutoff/lakes.
A second attempt should change the data, model input, loss or architecture,
not simply resample difficult masks again.

Full report: `results/ufrin/hardmask_ft_seed0/experiment_report.md`  
Candidate metrics: `results/ufrin/hardmask_ft_seed0/candidate_metrics.csv`
