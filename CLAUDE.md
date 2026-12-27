# Early Sepsis Risk Prediction from ICU Time-Series Data using Missingness-Aware Dual-Branch Deep Learning with Adaptive Gated Fusion and Explainability
Model name: **CTMF-Net** (Clinical Trajectory and Missingness Fusion Network). Major Project Phase-2.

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
- **Cleaning first** (`clean_values`, before any feature): values outside the plausible range become NaN (= not measured). Ranges are wide, fixed medical knowledge, not fitted on data; `RANGES` in the code is the source. Counts per variable: `results/cleaning_report.csv` (1,719 of 10.5M values removed, mostly Resp, FiO2, O2Sat).
  - Vitals: HR 20–300, O2Sat 50–100, Temp 25–45 °C, SBP 40–300, MAP 20–250, DBP 10–200, Resp 2–80, EtCO2 5–100.
  - Blood gas: BaseExcess −40–40, HCO3 2–60, FiO2 0.21–1.0, pH 6.5–8.0, PaCO2 10–150, SaO2 20–100, Lactate 0.1–30.
  - Chemistry: AST 1–20000, BUN 1–250, Alkalinephos 5–3000, Calcium 0.5–20 (data mixes ionised ~1 and total ~8), Chloride 60–150, Creatinine 0.1–25, Bilirubin_direct 0–50, Bilirubin_total 0–60, Glucose 10–1000, Magnesium 0.5–10, Phosphate 0.2–20, Potassium 1.5–12, TroponinI 0–500.
  - Blood count / clotting: Hct 5–70, Hgb 2–25, PTT 10–250, WBC 0–500, Fibrinogen 20–2000, Platelets 1–2000.
- **Signals with no training values** (main: none; cross_hospital: EtCO2) are treated as never measured in every part: mask 0, gap = hours since admission, value/delta/rolling 0.
- Observation mask M[t,f] = 1 if variable f was measured at hour t (34 vitals and labs).
- Time gap D[t,f] = hours since f was last measured (0 if measured now; hours since admission if never), clipped at 72, then log1p.
- Imputation: forward-fill within patient, then training-set median.
- Change (delta) features: value minus its previous measured value.
- Patient-context features (since admission): running max/min of key vitals and labs (HR, Resp, Temp, MAP, Lactate, WBC, Creatinine), count of labs measured so far, ICULOS.
- z-score using training statistics only; delta mean/std use measured hours only (unmeasured hours are all 0 and would shrink the std); z capped at ±20. Save processed data once to `data/processed/`.

## Models (all on the same splits)
1. Logistic Regression: flat features (last values, masks, gaps, 3-h rolling mean/std/diff, context features), class_weight balanced.
2. XGBoost: same flat features, scale_pos_weight, early stopping on validation AUPRC.
3. GRU-D (Che et al., 2018): input decay toward the empirical mean and hidden-state decay from time gaps.
4. **CTMF-Net (proposed)**:
   - Runs over the **whole ICU stay causally** (one-directional) and predicts **every hour** (sequence-to-sequence; loss masked on padding).
   - Branch 1, Clinical Trajectory: [values, deltas, context, static, 3-h rolling mean/std/diff of the 8 vitals] (113 inputs, same information as XGBoost) → Linear(64) → 2 × causal Conv1D(k=3, left padding only, 64, ReLU, dropout 0.1) → GRU(64) → h_c.
     **No BatchNorm**: in training mode it computes statistics over the whole padded batch, including future hours and padding, which leaks across time.
   - Branch 2, Measurement Pattern: feature-wise embedding: each of the 34 variables maps [mask, log1p(gap hours)] with its OWN Linear(2→8) + ReLU (one einsum; the ReLU stops it collapsing into the next layer) → concat (34·8) → Linear(64) + ReLU → GRU(64) → h_m.
   - Adaptive gated fusion: g = sigmoid(W_g[h_c; h_m] + b_g) (64-dim, per hour); h = g·h_c + (1−g)·h_m. Gate values returned with `return_gate=True` for interpretability.
   - Head: Linear(64→32) → ReLU → Dropout(0.2) → Linear(32→1) → logit per hour (sigmoid gives risk).
   - Size: **110,577 parameters** (clinical-only 59,073; missingness-only 45,361; concat fusion has the same size as gate).
   - Ablation flags (src/train.py): `--branch {both,clinical,missing}`, `--fusion {gate,concat}`, `--no_mask`, `--no_gap`, `--window N` (only the last N hours; zero padding before admission).
- Training (src/train.py, same for GRU-D and CTMF-Net): AdamW, lr 1e-3 (also try 5e-4; choose lr per model by best **validation** AUPRC), weight decay 1e-4, grad clip 1.0, early stopping on validation AUPRC (patience 10), weighted patient sampling (~25% septic, 8000 patients per epoch) + focal loss (alpha 0.25, gamma 2), batch 64. Checkpoints in `checkpoints/<run name>_<scenario>.pt`.
- Run names: each variant gets a unique name (e.g. `ctmf_net_clinical`, `ctmf_net_w12`) plus an optional `--tag` suffix (e.g. `--tag lr5e-4`), so checkpoints and predictions never overwrite each other. `--quick` (500 patients, 2 epochs) is a smoke test and writes to `results/runs_quick.csv` (git-ignored). Training logs go to `results/logs/`.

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

## Dashboard (app/streamlit_app.py, Streamlit)
Run: `streamlit run app/streamlit_app.py`. Pages in `app/views/`, shared theme/charts in `app/components/`; data made by `app/precompute_demo.py`. Reads saved test predictions only.
`app/demo_data/` (12 test patients, CC BY 4.0, credited in the footer) is committed on purpose so the app runs from a fresh clone.
Patient selector, hourly risk trend with threshold (Plotly), alert history with tiers, top SHAP features, branch contribution (gate), calibration curve, model comparison tab. Disclaimer: research prototype, not for clinical use.

## Folder layout
```
data/raw/  data/processed/        (git-ignored)
src/  load_data.py  preprocess.py  flat_features.py  dataset.py
      models/ logistic.py  xgb.py  gru_d.py  ctmf_net.py
      train.py  evaluate.py  calibrate.py  alerts.py  explain.py
      evaluate_sepsis_score.py   (official)
notebooks/  01_eda.ipynb  colab_train.ipynb
results/  runs.csv  figures/  logs/   (predictions/ and runs_quick.csv git-ignored)
checkpoints/                      (git-ignored)
app/  streamlit_app.py  precompute_demo.py  views/  components/  demo_data/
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
