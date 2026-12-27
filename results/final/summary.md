# Final findings (test set, written from results/runs.csv by src/final_report.py)

- **CTMF-Net is level with GRU-D on the main test.** AUPRC 0.106 ± 0.008 vs 0.099 ± 0.003, Utility 0.354 ± 0.003 vs 0.349 ± 0.003, AUROC 0.813 vs 0.816 (3 seeds each). The gaps are about the size of the seed-to-seed spread.
- **XGBoost is the strongest single model** on the main test (AUPRC 0.124, Utility 0.401, single run).
- **The CTMF-Net + XGBoost ensemble is best overall** in both scenarios (main AUPRC 0.131, Utility 0.406; cross-hospital AUPRC 0.063, Utility 0.248): combining the two is where CTMF-Net adds value.
- **Cross-hospital, CTMF-Net is more stable across seeds.** Utility 0.178 ± 0.006 vs GRU-D 0.180 ± 0.044 (GRU-D seeds range 0.146–0.229); GRU-D has the higher AUROC (0.773 vs 0.752). Both deep models trail XGBoost on cross-hospital Utility (0.236).
- **All models lose a lot when moved to another hospital** (e.g. CTMF-Net AUPRC 0.106 → 0.059).
- **The clinical branch alone is clearly worse on AUPRC**: 0.085 on main (below seed range) and 0.051 cross-hospital (below seed range). Exception: its cross-hospital Utility (0.190) is above seed range.
- **The missingness branch alone is the best variant cross-hospital**: AUPRC 0.083 and Utility 0.269, above seed range (full model 0.055–0.062). On main it is within seed range on AUPRC (0.104) but below seed range on Utility (0.344). Measurement patterns transfer across hospitals better than raw values here.
- **Mask, time gap and gate are not individually distinguishable from seed noise** (main test only): no mask input: AUPRC 0.100 (within seed range), Utility 0.353 (within seed range); no time-gap input: AUPRC 0.104 (within seed range), Utility 0.351 (within seed range); concat fusion (no gate): AUPRC 0.101 (within seed range), Utility 0.350 (below seed range). The full model's Utility range is very narrow (SD 0.003), so a value 0.001 below it is not a meaningful difference.
- **Limits of this evidence**: ablation variants are single runs (seed 42); only CTMF-Net and GRU-D have 3 seeds; the cross-hospital test is not fully blind (the EtCO₂ data issue was found by looking at a test score).
- **Do not compare to the base paper's AUROC (0.832)**: the protocols differ (splits, labels, metric scope).
