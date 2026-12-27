# Early Sepsis Risk Prediction from ICU Time-Series Data using Missingness-Aware Dual-Branch Deep Learning with Adaptive Gated Fusion and Explainability

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ctmf-net-sepsis.streamlit.app)

**Live demo:** https://ctmf-net-sepsis.streamlit.app (12 precomputed test patients; no model runs in the browser app)

**CTMF-Net (Clinical Trajectory and Missingness Fusion Network): an hourly sepsis early-warning model that reads both what was measured in the ICU *and* when it was measured, with calibrated risks, prioritised alerts and explanations.**

![CTMF-Net dashboard: patient monitor](app/screenshots/1_patient_monitor.png)

> ⚠ Research prototype built for an academic project. **Not for clinical use.**

## The problem
Sepsis is the body's extreme response to an infection, and every hour of delayed treatment raises the risk of death. The early signs hide in ICU data that is noisy and irregular: vitals arrive hourly, but many labs are measured rarely, and more than 90% of some lab values are missing. Most models fill those gaps and move on. Yet a lactate test is ordered *because* a clinician is worried, so **the missing data is itself a clue**.

**Key idea.** CTMF-Net (Clinical Trajectory and Missingness Fusion Network) reads each ICU stay hour by hour with two branches: one for the **clinical values**, one for the **measurement pattern** (what was checked, and how long ago). A learned **gate** decides each hour how much to trust each branch. Each prediction uses only the past hours, never the future.

## Architecture
- **Clinical Trajectory branch:** values, changes, running max/min, 3-hour trends and demographics (113 inputs) → Linear(64) → 2 × causal Conv1D (kernel 3, left padding only) → GRU(64).
- **Measurement Pattern branch:** for each of the 34 vitals and labs, [measured now?, log hours since last measured] → its own small Linear(2→8) per variable → Linear(64) → GRU(64).
- **Adaptive gated fusion:** g = σ(W[h_c; h_m] + b), h = g·h_c + (1 − g)·h_m, one gate per hour. The gate values are saved for interpretation.
- **Head:** Linear(64→32) → ReLU → Dropout → Linear(32→1), giving a risk for **every hour** of the stay.
- **Size and training:** 110,577 parameters. Trained with focal loss, a septic-enriched patient sampler, AdamW and early stopping on validation AUPRC. No BatchNorm, because its batch statistics would leak future hours.

## Dataset
[PhysioNet/CinC Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/), open access under **CC BY 4.0**.
- 40,336 ICU patients from 2 hospitals (A: 20,336, B: 20,000), 1,552,210 patient-hours.
- 40 variables: 8 vitals, 26 labs, 6 demographic/ICU fields. The label is the official hourly `SepsisLabel`.
- 2,932 septic patients (7.3%); only 1.8% of hours are labelled positive.

The data is **not included** in this repository. Download `training_setA` and `training_setB` from the link above into `data/raw/`.

**Protocol:** a stratified 70/15/15 split *by patient*, plus a cross-hospital test (train on A, test on B). All statistics are fitted on training patients only, and thresholds are chosen on validation. The test set is scored once.

## Results
Test set. CTMF-Net and GRU-D are reported as mean ± SD over 3 seeds (42, 1, 2). The other models are single runs. AUPRC is the main metric (only 1.8% of hours are positive); Utility is the official challenge score.

**Main test** (both hospitals mixed)

| Model | AUROC | AUPRC | F1 | Utility |
|---|---|---|---|---|
| Logistic Regression | 0.808 | 0.102 | 0.111 | 0.361 |
| XGBoost | 0.834 | 0.124 | 0.126 | 0.401 |
| GRU-D | 0.816 ± 0.003 | 0.099 ± 0.003 | 0.116 ± 0.008 | 0.349 ± 0.003 |
| **CTMF-Net** | 0.813 ± 0.002 | 0.106 ± 0.008 | 0.112 ± 0.007 | 0.354 ± 0.003 |
| **CTMF-Net + XGBoost** | **0.838** | **0.131** | 0.119 | **0.406** |

**Cross-hospital** (train on Hospital A, test on Hospital B)

| Model | AUROC | AUPRC | F1 | Utility |
|---|---|---|---|---|
| Logistic Regression | 0.699 | 0.049 | 0.101 | 0.179 |
| XGBoost | 0.777 | 0.060 | 0.108 | 0.236 |
| GRU-D | 0.773 ± 0.011 | 0.058 ± 0.003 | 0.077 ± 0.012 | 0.180 ± 0.044 |
| **CTMF-Net** | 0.752 ± 0.002 | 0.059 ± 0.004 | 0.092 ± 0.006 | 0.178 ± 0.006 |
| **CTMF-Net + XGBoost** | **0.784** | **0.063** | 0.111 | **0.248** |

**Key findings** (full list in [results/final/summary.md](results/final/summary.md))
- **CTMF-Net is level with GRU-D** on the main test (AUPRC 0.106 vs 0.099, Utility 0.354 vs 0.349). The gaps are about the size of the seed-to-seed spread. XGBoost is the strongest single model.
- **The CTMF-Net + XGBoost ensemble is best overall** in both scenarios. CTMF-Net adds the most value in combination.
- **Cross-hospital, CTMF-Net is far more stable across seeds** (Utility SD 0.006 vs 0.044 for GRU-D), although GRU-D has the higher AUROC.
- **Measurement patterns matter.** The clinical branch alone is clearly worse on AUPRC. The missingness branch alone is the best variant cross-hospital (AUPRC 0.083 vs 0.055–0.062 for the full model).
- **Mask, time gap and gate are not individually distinguishable from seed noise.** Removing any one of them keeps the main-test AUPRC within the full model's 3-seed range.

![Model comparison](results/figures/final_model_comparison.png)
![Ablation vs seed range](results/figures/ablation_auprc.png)

## Reliability and explainability
- **Calibration:** Platt scaling, fitted on validation, brings CTMF-Net's expected calibration error (ECE) on the main test from **0.144 to 0.0003**. A 5% risk then means about 5 in 100 such hours are septic.
- **Alert prioritisation:** a 6-hour cooldown per patient plus low/medium/high priority levels.
  - Main test: CTMF-Net alerts fall from 37,165 to 8,843 (**−76%**) while septic patients detected barely change (81.1% → 80.7%).
  - Cross-hospital: alerts fall by 66%.
- **Explanations:** SHAP shows which inputs drive each risk. About 80% of the importance comes from clinical values and 20% from the measurement pattern. The fusion gate mostly tracks time in the ICU: it trusts patterns early in the stay and values later.
- **Dashboard** (Streamlit): replay a patient's stay hour by hour, with the risk trend, risk level, alerts, SHAP explanations, gate value, model comparison and calibration curves.

## How to run
```bash
# 1. Setup (Python 3.11)
python -m venv .venv
.venv\Scripts\activate                # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

# 2. Data: put training_setA/ and training_setB/ in data/raw/, then
python src/load_data.py               # all .psv files -> one parquet
python src/preprocess.py              # cleaning, causal features, patient splits, training-only stats

# 3. Baselines (both scenarios)
python -m src.models.logistic --tag clean
python -m src.models.xgb --tag clean

# 4. Deep models (GPU recommended; ~75 min per run on a laptop CPU)
python -m src.train --model gru_d    --scenario main --lr 5e-4 --ema 0.999 --tag lr5e-4_ema_clean
python -m src.train --model ctmf_net --scenario main --lr 5e-4 --ema 0.999 --tag lr5e-4_ema_clean
#   add --scenario cross_hospital, --seed 1, or an ablation flag:
#   --branch clinical|missing, --fusion concat, --no_mask, --no_gap

# 5. Ensemble, calibration, alerts, explanations, final tables and figures
python -m src.ensemble
python -m src.calibrate --run ctmf_net_lr5e-4_ema_clean --scenario main
python -m src.alerts    --run ctmf_net_lr5e-4_ema_clean --scenario main
python -m src.explain   --run ctmf_net_lr5e-4_ema_clean --scenario main
python -m src.final_report

# 6. Dashboard (runs from a fresh clone: demo data for 12 test patients is included)
streamlit run app/streamlit_app.py
```
Every run appends one row to `results/runs.csv`. Seeds are fixed.

## Project structure
```
src/
  load_data.py  preprocess.py  flat_features.py  dataset.py
  models/        logistic.py  xgb.py  gru_d.py  ctmf_net.py
  train.py  evaluate.py  ensemble.py  calibrate.py  alerts.py  explain.py
  final_report.py  evaluate_sepsis_score.py (official challenge scoring)
app/             streamlit_app.py  views/  components/  demo_data/  precompute_demo.py
results/         runs.csv  final/  figures/  logs/
notebooks/       01_eda.ipynb
data/            raw/  processed/   (not in git)
```

## Limitations
- CTMF-Net does **not** beat XGBoost as a single model. It is level with GRU-D, and its value shows mainly in the ensemble.
- The data is retrospective, from 2 hospitals. There has been no prospective or clinical validation.
- The cross-hospital test is not fully blind: a data issue (EtCO₂ never recorded in Hospital A) was found by looking at a test score and then fixed.
- The fusion gate mostly follows time in the ICU, so it is not a sepsis detector on its own.
- Ablation variants are single runs, and some were run on the main split only. Variance comes from 3 seeds, not cross-validation. Results are not comparable with the original challenge leaderboard, because the protocols differ.

**Research prototype, not for clinical use.**

## Author
**P. Priyanka**, B.Tech CSE (Data Science), GRIET, 2027
Data: PhysioNet/CinC Challenge 2019 (Reyna et al., *Critical Care Medicine*, 2020), CC BY 4.0.
