# Ablation vs the full CTMF-Net (test set)

Each variant is a single run (seed 42). The full model is shown as mean ± SD and min–max over 3 seeds (42, 1, 2). A variant inside the full model's seed range cannot be told apart from retraining with another seed.

## Main test

**AUPRC**, full CTMF-Net: 0.106 ± 0.008 (range 0.099–0.115)

| Variant | AUPRC | vs full-model seed range |
|---|---|---|
| Clinical branch only | 0.085 | below seed range |
| Missingness branch only | 0.104 | within seed range |
| Concat fusion (no gate) | 0.101 | within seed range |
| No mask input | 0.100 | within seed range |
| No time-gap input | 0.104 | within seed range |

**Utility**, full CTMF-Net: 0.354 ± 0.003 (range 0.351–0.357)

| Variant | Utility | vs full-model seed range |
|---|---|---|
| Clinical branch only | 0.311 | below seed range |
| Missingness branch only | 0.344 | below seed range |
| Concat fusion (no gate) | 0.350 | below seed range |
| No mask input | 0.353 | within seed range |
| No time-gap input | 0.351 | within seed range |

## Cross-hospital (A → B)

**AUPRC**, full CTMF-Net: 0.059 ± 0.004 (range 0.055–0.062)

| Variant | AUPRC | vs full-model seed range |
|---|---|---|
| Clinical branch only | 0.051 | below seed range |
| Missingness branch only | 0.083 | above seed range |
| Concat fusion (no gate) | — | not run |
| No mask input | — | not run |
| No time-gap input | — | not run |

**Utility**, full CTMF-Net: 0.178 ± 0.006 (range 0.171–0.183)

| Variant | Utility | vs full-model seed range |
|---|---|---|
| Clinical branch only | 0.190 | above seed range |
| Missingness branch only | 0.269 | above seed range |
| Concat fusion (no gate) | — | not run |
| No mask input | — | not run |
| No time-gap input | — | not run |
