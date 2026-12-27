# Main results (test set)

CTMF-Net and GRU-D: mean ± SD over 3 seeds (42, 1, 2). Logistic Regression, XGBoost and the CTMF-Net + XGBoost ensemble: single run (the ensemble uses the seed-42 CTMF-Net). Thresholds chosen on validation (max Utility).

## Main test

| Model | AUROC | AUPRC | F1 | Utility | Runs |
|---|---|---|---|---|---|
| Logistic Regression | 0.808 | 0.102 | 0.111 | 0.361 | single run (seed 42) |
| XGBoost | 0.834 | 0.124 | 0.126 | 0.401 | single run (seed 42) |
| GRU-D | 0.816 ± 0.003 | 0.099 ± 0.003 | 0.116 ± 0.008 | 0.349 ± 0.003 | mean ± SD, seeds 42/1/2 |
| CTMF-Net | 0.813 ± 0.002 | 0.106 ± 0.008 | 0.112 ± 0.007 | 0.354 ± 0.003 | mean ± SD, seeds 42/1/2 |
| CTMF-Net + XGBoost | 0.838 | 0.131 | 0.119 | 0.406 | single run (seed 42) |

## Cross-hospital (A → B)

| Model | AUROC | AUPRC | F1 | Utility | Runs |
|---|---|---|---|---|---|
| Logistic Regression | 0.699 | 0.049 | 0.101 | 0.179 | single run (seed 42) |
| XGBoost | 0.777 | 0.060 | 0.108 | 0.236 | single run (seed 42) |
| GRU-D | 0.773 ± 0.011 | 0.058 ± 0.003 | 0.077 ± 0.012 | 0.180 ± 0.044 | mean ± SD, seeds 42/1/2 |
| CTMF-Net | 0.752 ± 0.002 | 0.059 ± 0.004 | 0.092 ± 0.006 | 0.178 ± 0.006 | mean ± SD, seeds 42/1/2 |
| CTMF-Net + XGBoost | 0.784 | 0.063 | 0.111 | 0.248 | single run (seed 42) |
