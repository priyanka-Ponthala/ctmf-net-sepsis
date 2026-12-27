"""Page 4, About: problem, data, architecture, objectives and limitations."""
import streamlit as st

from components import ui
from components.theme import CLINICAL, PATTERN, PRIMARY

GITHUB_URL = "https://github.com/priyanka-Ponthala/ctmf-net-sepsis"
DEMO_URL = "https://ctmf-net-sepsis.streamlit.app"

ui.header("About CTMF-Net", "Early Sepsis Risk Prediction from ICU Time-Series Data using Missingness-Aware Dual-Branch Deep Learning with Adaptive Gated Fusion and Explainability. CTMF-Net = Clinical Trajectory and Missingness Fusion Network.")

c1, c2 = st.columns([3, 2])
with c1, st.container(key="card_problem"):
    ui.section("The problem")
    st.markdown("""
Sepsis is the body's extreme response to infection. Every hour of delayed treatment raises the risk of death,
but early signs hide in noisy, irregular ICU data. Labs such as lactate are taken only when a clinician is worried,
so **what was measured, and when, is itself a clue**.

CTMF-Net predicts a sepsis risk **every hour** from everything measured so far (never from the future),
reads both the values and the measurement pattern, and explains each prediction.
""")
with c2, st.container(key="card_data"):
    ui.section("Dataset", "PhysioNet / CinC Challenge 2019 (open access, CC BY 4.0)")
    ui.info_rows({"Patients": "40,336", "Hospitals": "2 (A: 20,336 · B: 20,000)", "Patient-hours": "1,552,210",
                  "Variables": "8 vitals · 26 labs · 6 demographics", "Septic patients": "2,932 (7.3%)",
                  "Septic-labelled hours": "≈ 1.8%"})

with st.container(key="card_arch"):
    ui.section("Architecture", "Two branches read the same stay hour by hour; a learned gate mixes them per hour.")
    st.markdown(f"""
<div class="arch">
  <div class="arch-box" style="background:rgba(34,211,238,.07);border:1px solid {CLINICAL}">
    <b style="color:{CLINICAL}">① Clinical Trajectory branch: what the numbers are</b><br>
    values · changes · running max/min · 3-h trends · age, unit (113 inputs)<br>
    <span class="arch-step">Linear 64 → 2 × causal Conv1D (k = 3) → GRU 64 → h<sub>c</sub></span>
  </div>
  <div class="arch-box" style="background:rgba(167,139,250,.08);border:1px solid {PATTERN}">
    <b style="color:{PATTERN}">② Measurement Pattern branch: what was checked, and when</b><br>
    for each of 34 variables: measured now? · hours since last measured<br>
    <span class="arch-step">own Linear 2 → 8 per variable → Linear 64 → GRU 64 → h<sub>m</sub></span>
  </div>
</div>
<div class="arch-box" style="margin-top:12px;background:rgba(148,163,184,.06);border:1px solid #334155;text-align:center">
  <b style="color:{PRIMARY}">③ Adaptive gated fusion</b> &nbsp; g = σ(W [h<sub>c</sub>; h<sub>m</sub>] + b), &nbsp;
  h = g · h<sub>c</sub> + (1 − g) · h<sub>m</sub> &nbsp; → &nbsp;
  <b>④ Head</b> → hourly risk → Platt calibration → prioritised alerts
  <br><span class="arch-step">110,577 parameters · causal: hour t only sees hours ≤ t · trained with focal loss on a septic-enriched sampler</span>
</div>""", unsafe_allow_html=True)

c1, c2 = st.columns(2)
with c1, st.container(key="card_goals"):
    ui.section("Objectives")
    st.markdown("""
1. To develop a missingness-aware data pipeline that turns irregular PhysioNet 2019 records into causal hourly sequences with observation masks and time gaps.
2. To design the CTMF-Net architecture in PyTorch, fusing a Temporal CNN-GRU clinical branch with a missingness encoder through adaptive gated fusion.
3. To implement and optimize CTMF-Net with focal loss and weighted sampling, and enhance it with calibration, alert prioritization, SHAP and gate analysis.
4. To evaluate and compare CTMF-Net with Logistic Regression, XGBoost and GRU-D using AUROC, AUPRC, F1 and Utility Score, with ablation and a cross-hospital test.
""")
with c2, st.container(key="card_limits"):
    ui.section("Limitations")
    st.markdown("""
- On the main test, CTMF-Net is level with GRU-D and below XGBoost; its value shows mainly in the **ensemble**.
- Retrospective data from 2 hospitals; no prospective or clinical validation.
- The cross-hospital result is not fully blind: a data issue (EtCO₂) was found by looking at a test score.
- The fusion gate mostly follows time in ICU, so it is not a sepsis detector on its own.
- This demo shows 12 test patients; SHAP is precomputed at 3 hours per patient.
""")

st.markdown(f"Code: [{GITHUB_URL}]({GITHUB_URL})  \nLive demo: [{DEMO_URL}]({DEMO_URL})")
ui.footer()
