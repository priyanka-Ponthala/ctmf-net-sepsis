"""Page 3, Explainability: which inputs drive CTMF-Net (SHAP) and how the fusion gate behaves."""
import pandas as pd
import streamlit as st

from components import charts, data, ui
from components.theme import PLOTLY_CONFIG

S = data.summary()
SCENARIOS = {"Main test": "main", "Cross-hospital (A → B)": "cross_hospital"}
# ICU hour explains this share of gate variation (test hours), from the gate-vs-time analysis.
GATE_TIME_SHARE = {"main": 0.58, "cross_hospital": 0.65}

ui.header("Explainability", "What CTMF-Net looks at (SHAP) and which branch it trusts (fusion gate).")
choice = st.segmented_control("Scenario", list(SCENARIOS), default="Main test", key="xai_scenario",
                              label_visibility="collapsed") or "Main test"
scen = SCENARIOS[choice]
shap = pd.DataFrame(S["shap"][scen])
share = (shap.groupby("group")["importance"].sum() / shap["importance"].sum()).reindex(["clinical values", "measurement pattern"])

left, right = st.columns([2, 3])
with left, st.container(key="card_donut"):
    ui.section("Clinical vs measurement pattern",
               "Share of total SHAP importance, 300 test patients (half septic), risk at the last hour.")
    st.plotly_chart(charts.shap_donut(share.to_dict()), width="stretch", config=PLOTLY_CONFIG, theme=None)
    ui.muted("Clinical values = values, changes, running max/min, 3-h trends, age/unit. "
             "Measurement pattern = which variables were measured and how long ago.")
with right, st.container(key="card_top"):
    ui.section("Top inputs", "Mean |SHAP|: how strongly an input moves the risk, up or down.")
    st.plotly_chart(charts.top_features(shap), width="stretch", config=PLOTLY_CONFIG, theme=None)

with st.container(key="card_gate"):
    ui.section("Fusion gate over the ICU stay",
               "g = 1 → only the clinical branch, g = 0 → only the measurement-pattern branch. Dots = mean, whiskers = middle 50% of hours.")
    c1, c2 = st.columns([3, 1], vertical_alignment="center")
    gate = S["gate"][scen]
    c1.plotly_chart(charts.gate_over_time(gate), width="stretch", config=PLOTLY_CONFIG, theme=None)
    with c2:
        g = {r["group"]: r["mean_g"] for r in gate}
        ui.kpi("Septic patients", f"{g['Septic patients']:.3f}", "mean gate, all hours")
        st.write("")
        ui.kpi("Non-septic patients", f"{g['Non-septic patients']:.3f}", "mean gate, all hours")
    ui.callout(f"<b>Finding:</b> the gate leans on measurement patterns early in the stay and on clinical values later, "
               f"as measurements accumulate. Time in ICU explains about {GATE_TIME_SHARE[scen]:.0%} of the gate's variation; "
               "after removing that trend it barely differs inside vs outside the sepsis window, "
               "so the gate is a sign of how much data exists, not a sepsis detector.")

ui.footer()
