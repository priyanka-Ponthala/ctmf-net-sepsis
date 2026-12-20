"""Page 2, Model Performance: test results of all five models, alert burden and calibration."""
import streamlit as st

from components import charts, data, ui
from components.theme import PLOTLY_CONFIG

S = data.summary()
SCENARIOS = {"Main test": "main", "Cross-hospital (A → B)": "cross_hospital"}
NOTES = {"main": "Patients of both hospitals mixed; 70/15/15 split by patient.",
         "cross_hospital": "Trained on Hospital A only, tested on all 20,000 Hospital B patients."}

ui.header("Model Performance", "Test-set results. Thresholds and settings were chosen on validation patients only; the test set was scored once.")
choice = st.segmented_control("Scenario", list(SCENARIOS), default="Main test", key="perf_scenario",
                              label_visibility="collapsed") or "Main test"
scen = SCENARIOS[choice]
models = S["models"][scen]
ui.muted(NOTES[scen])


def best(metric: str) -> str:
    return max(models, key=lambda m: m[metric])["name"]


singles = [m for m in models if "+" not in m["name"]]
top_single = max(singles, key=lambda m: m["auprc"])["name"]
ui.callout(f"Best single model by AUPRC (main metric): <b>{top_single}</b>. "
           f"Best overall: <b>{best('auprc')}</b>. 95% confidence intervals overlap for several models, "
           "so small differences should not be over-read.")

with st.container(key="card_metrics"):
    ui.section("Metric comparison", "Bars = test value, whiskers = patient-level bootstrap 95% CI. "
                                    "Each metric has its own scale (AUROC is zoomed in).")
    cols = st.columns(3)
    for col, (metric, title) in zip(cols, (("auroc", "AUROC"), ("auprc", "AUPRC (main metric)"), ("utility", "Utility score"))):
        col.plotly_chart(charts.metric_bars(models, metric, title), width="stretch", config=PLOTLY_CONFIG, theme=None, key=f"bar_{metric}")

with st.container(key="card_table"):
    ui.section("Results table", "Best value per column in bold. Cyan edge = proposed model and ensemble.")
    metrics = [("auroc", "AUROC", True), ("auprc", "AUPRC", True), ("f1", "F1", False), ("utility", "Utility", True),
               ("precision", "Precision", False), ("recall", "Recall", False)]
    head = "".join(f"<th>{label}</th>" for _, label, _ in metrics)
    rows = []
    for m in models:
        cells = []
        for key, _, ci in metrics:
            v = f"{m[key]:.3f}"
            if m[key] == max(x[key] for x in models):
                v = f"<b>{v}</b>"
            if ci:
                v += f' <span class="ci">[{m[key + "_lo"]:.3f}–{m[key + "_hi"]:.3f}]</span>'
            cells.append(f"<td>{v}</td>")
        hl = ' class="hl"' if m["name"].startswith("CTMF") else ""
        rows.append(f"<tr{hl}><td>{m['name']}</td>{''.join(cells)}</tr>")
    st.markdown(f'<table class="results"><tr><th>Model</th>{head}</tr>{"".join(rows)}</table>', unsafe_allow_html=True)

left, right = st.columns([1, 1])
with left, st.container(key="card_alerts"):
    ui.section("Alert burden", "Same calibrated risks and threshold; prioritisation adds a 6-h cooldown per patient "
                               "(unless risk rises by 0.20 or turns High) and low/medium/high priority levels.")
    alerts = S["alerts"][scen]
    st.plotly_chart(charts.alert_burden(alerts), width="stretch", config=PLOTLY_CONFIG, theme=None)
    rows = []
    for name, table in alerts.items():
        e, pr = (next(r for r in table if r["rule"] == k) for k in ("every_hour", "prioritized"))
        rows.append(f"<tr><td>{name}</td><td>{e['septic_detected']:.0%} → {pr['septic_detected']:.0%}</td>"
                    f"<td>{e['septic_early_6h']:.0%} → {pr['septic_early_6h']:.0%}</td>"
                    f"<td>{e['false_per_true']:.1f} → {pr['false_per_true']:.1f}</td></tr>")
    st.markdown('<table class="results"><tr><th>Model</th><th>Detected</th><th>≥ 6 h early</th>'
                f'<th>False / true</th></tr>{"".join(rows)}</table>', unsafe_allow_html=True)
    ui.muted("Every hour → prioritised. Fewer alerts, nearly the same patients caught; "
             "false alerts per true alert rise slightly because repeated true alerts are also silenced.")

with right, st.container(key="card_calib"):
    ui.section("Calibration (CTMF-Net)", "Platt scaling fitted on validation, shown on test: "
                                         "after calibration a 5% risk means about 5 in 100 such hours are septic. "
                                         "Each dot = one tenth of the test hours.")
    cal = S["calibration"][scen]
    st.plotly_chart(charts.reliability(cal["CTMF-Net"], "CTMF-Net"), width="stretch", config=PLOTLY_CONFIG,
                    theme=None, key="calib_ctmf")
    with st.expander("XGBoost calibration"):
        st.plotly_chart(charts.reliability(cal["XGBoost"], "XGBoost"), width="stretch", config=PLOTLY_CONFIG,
                        theme=None, key="calib_xgb")

ui.footer()
