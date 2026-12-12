# CTMF-Net: Early Sepsis Risk Prediction from ICU Time-Series Data

Explainable dual-branch, missingness-aware deep learning with adaptive gated fusion for hourly sepsis risk prediction on the PhysioNet/CinC 2019 dataset.

> Research prototype for an academic project. Not for clinical use.

## Overview
CTMF-Net (Clinical Trajectory and Missingness Fusion Network) learns two things separately:
- **Clinical trajectory**: how vital signs and lab values change over time (Temporal CNN + GRU).
- **Measurement pattern**: which values were measured and how long ago (observation masks + time gaps).

An adaptive gate fuses the two branches to estimate hourly sepsis risk. The model is compared with Logistic Regression, XGBoost and GRU-D, and evaluated for cross-hospital generalization, calibration and alert burden.

## Dataset
PhysioNet/CinC 2019 Sepsis Challenge (open access, CC BY 4.0): 40,336 ICU patients from two hospital systems.
Download `training_setA` and `training_setB` from https://physionet.org/content/challenge-2019/1.0.0/ into `data/raw/`.

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Project status
- [ ] Phase 0: Setup
- [ ] Phase 1: Data & preprocessing
- [ ] Phase 2: Evaluation + Logistic Regression / XGBoost
- [ ] Phase 3: GRU-D
- [ ] Phase 4: CTMF-Net
- [ ] Phase 5: Experiments (ablation, cross-hospital, CV)
- [ ] Phase 6: Calibration, alert prioritization, SHAP, gate analysis
- [ ] Phase 7: Streamlit dashboard

## Results
_Coming soon._
