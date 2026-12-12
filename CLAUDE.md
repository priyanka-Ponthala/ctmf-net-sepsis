# CTMF-Net — Early Sepsis Risk Prediction (Major Project Phase-2)

## What this project is
Explainable dual-branch, missingness-aware deep learning with adaptive gated fusion for **hourly sepsis risk prediction** from ICU time series (PhysioNet/CinC 2019).
Proposed model: **CTMF-Net** (Clinical Trajectory and Missingness Fusion Network).
Student project, built by one person. Code must stay **short, readable and well commented**: the student must be able to explain every file in a viva or job interview.

## Dataset
- PhysioNet/CinC 2019 Sepsis Challenge, open access (CC BY 4.0).
- `data/raw/training_setA/` (20,336 patients, Hospital A) and `data/raw/training_setB/` (20,000 patients, Hospital B); one `.psv` file per patient, one row per hour.
- 40 variables: 8 vitals (HR, O2Sat, Temp, SBP, MAP, DBP, Resp, EtCO2), 26 labs, 6 demographic/ICU (Age, Gender, Unit1, Unit2, HospAdmTime, ICULOS). Target: `SepsisLabel` (0/1 per hour).
- Keep the official challenge labels. ~1.8% of patient-hours positive. Many labs >90% missing; keep them, because missingness is a signal.
- Official scoring code `evaluate_sepsis_score.py` (Utility Score) goes in `src/`.
- **Never commit data.** `data/` is in `.gitignore`.

## Golden rules (never break these)
1. **Split by patient, never by row.** Fixed stratified 70/15/15 split by patient; plus cross-hospital split (train A, test B).
2. **Fit everything on training patients only**: medians, means, std, scalers, calibration (calibration on validation).
3. **No future leakage**: a prediction at hour t may only use hours ≤ t.
4. Same splits and same features for every model, so the comparison is fair.
5. Choose thresholds and settings on **validation only**. Touch the test set once, at the end.
6. Fixed random seeds. Every experiment appends one row to `results/runs.csv`.

## Preprocessing (src/preprocess.py)
- Observation mask M[t,f] = 1 if variable f was measured at hour t (34 vitals and labs).
- Time gap D[t,f] = hours since f was last measured (0 if measured now; hours since admission if never), clipped at 72, then log1p.
- Imputation: forward-fill within patient, then training-set median.
- Change (delta) features: value minus its previous measured value.
- Patient-context features (since admission): running max/min of key vitals and labs (HR, Resp, Temp, MAP, Lactate, WBC, Creatinine), count of labs measured so far, ICULOS.
- z-score using training statistics only. Save processed data once to `data/processed/`.

## Models (all on the same splits)
1. Logistic Regression: flat features (last values, masks, gaps, 3-h rolling mean/std/diff, context features), class_weight balanced.
2. XGBoost: same flat features, scale_pos_weight, early stopping on validation AUPRC.
3. GRU-D (Che et al., 2018): input decay toward the empirical mean and hidden-state decay from time gaps.
4. **CTMF-Net (proposed)**:
   - Runs over the **whole ICU stay causally** (one-directional) and predicts **every hour** (sequence-to-sequence; loss masked on padding).
   - Branch 1, Clinical Trajectory: values + deltas + context → Conv1D(k=3, causal padding, 64) → BatchNorm/ReLU → Conv1D(64) → GRU(64) → h_c.
   - Branch 2, Measurement Pattern: feature-wise embedding of [mask, log time gap] per variable → GRU(64) → h_m.
   - Adaptive gated fusion: g = sigmoid(W_g[h_c; h_m] + b_g); h = g·h_c + (1−g)·h_m. Gate values are saved for interpretability.
   - Head: Linear(64→32) → ReLU → Dropout(0.2) → Linear(32→1) → sigmoid.
   - Keep it small (about 100k parameters).
- Training: AdamW, lr 1e-3 (also try 5e-4), weight decay 1e-4, grad clip 1.0, early stopping on validation AUPRC (patience 10), weighted patient sampling + focal loss (alpha 0.25, gamma 2). Fixed-size epochs so Colab runs take minutes. Save checkpoints.

## Evaluation (src/evaluate.py)
AUROC, AUPRC (main metric), precision, recall, F1, confusion matrix, PhysioNet Utility Score, ECE and Brier, patient-level bootstrap 95% CIs (1000 resamples). Threshold: maximise Utility Score on validation, same rule for every model.

## Experiments
- E1 main comparison (4 models). E2 ablation: clinical branch only, missingness branch only, concat fusion vs gated fusion, no time gap, no mask, no focal loss/sampler, 12-h window vs full stay.
- E3 cross-hospital A→B (B→A if time allows). E4 3-fold patient-level CV (CTMF-Net and GRU-D only). E5 calibration before/after Platt scaling. E6 alert burden with and without prioritization.
- Do not claim to beat the base paper's AUROC (0.832); protocols differ.

## Reliability and explainability
- Platt scaling (isotonic as alternative) fitted on validation; reliability diagrams, ECE, Brier.
- Alert rule: alert when calibrated risk ≥ threshold; cooldown K = 6 h per patient unless risk rises by a margin or crosses a critical threshold; priority tiers low/medium/high. Report alerts per 1000 patient-hours, false alerts per true alert, repeated-alert rate, % septic patients alerted ≥3 h and ≥6 h early, median lead time, false alarms per patient-hour.
- SHAP: TreeExplainer for XGBoost; GradientExplainer on ~500–1000 test sequences for CTMF-Net; group features into clinical values vs measurement pattern. Gate analysis: mean gate value for septic vs non-septic hours.

## Dashboard (app/dashboard.py, Streamlit)
Reads saved test predictions only. Patient selector, hourly risk trend with threshold (Plotly), alert history with tiers, top SHAP features, branch contribution (gate), calibration curve, model comparison tab. Disclaimer: research prototype, not for clinical use.

## Folder layout
```
data/raw/  data/processed/        (git-ignored)
src/  load_data.py  preprocess.py  flat_features.py  dataset.py
      models/ logistic.py  xgb.py  gru_d.py  ctmf_net.py
      train.py  evaluate.py  calibrate.py  alerts.py  explain.py
      evaluate_sepsis_score.py   (official)
notebooks/  01_eda.ipynb  colab_train.ipynb
results/  runs.csv  figures/
app/  dashboard.py
```

## Environment
Windows laptop, VS Code, Python 3.11 venv (`.venv`). Deep models train on Google Colab GPU by cloning this repo and running `src/train.py`. Prefer scripts in `src/` over logic inside notebooks.

## Phases
0 Setup · 1 Data & preprocessing · 2 Evaluation + LR/XGBoost · 3 GRU-D · 4 CTMF-Net · 5 Experiments · 6 Calibration, alerts, SHAP, gate · 7 Dashboard & README.
Work one phase at a time. At the end of each phase: run it, show results, explain what was built in simple words, and suggest a git commit message.

## Working style
- Short, readable code; small functions; comments that explain *why*.
- Before writing a new module, say in 2–3 lines what it will do.
- After finishing, explain it simply (analogies welcome) so the student can defend it.
- Never invent results. Report numbers exactly as produced.
