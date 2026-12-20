"""Page 1, Patient Monitor: replay one ICU stay hour by hour, as a nurse would have seen it."""
import time

import streamlit as st

from components import charts, data, ui
from components.theme import MUTED, PLOTLY_CONFIG, TIER

VITAL_STRIP = [("HR", "Heart rate", "bpm", (60, 100)), ("MAP", "Mean art. pressure", "mmHg", (65, 105)),
               ("Temp", "Temperature", "°C", (36, 38)), ("Resp", "Resp. rate", "/min", (12, 20)),
               ("O2Sat", "O₂ saturation", "%", (94, 100))]
SPEEDS = {"1×": 0.8, "2×": 0.4, "4×": 0.15}             # seconds per replayed hour

info, hours = data.patients(), data.hours()
cfg, pats = info["settings"], info["patients"]


# ------------------------------------------------------------------ replay state
def stop_and_reset() -> None:                           # new patient: show the whole stay, not playing
    st.session_state.playing = False
    st.session_state.pop("icu_hour", None)


def play(first: int, last: int) -> None:
    if st.session_state.icu_hour >= last:               # at the end: start again from admission
        st.session_state.icu_hour = first
    st.session_state.playing = True


def pause() -> None:
    st.session_state.playing = False


def tier_of(risk: float) -> str:
    return "High" if risk >= cfg["high"] else "Medium" if risk >= cfg["medium"] else "Low"


# A link like ?patient=p119749&hour=150 opens that patient at that hour (handy for demos).
if "pid" not in st.session_state and st.query_params.get("patient") in pats:
    st.session_state.pid = st.query_params["patient"]
    if st.query_params.get("hour", "").isdigit():
        st.session_state.icu_hour = int(st.query_params["hour"])

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    pid = st.selectbox("Patient", list(pats), key="pid", on_change=stop_and_reset,
                       format_func=lambda p: f"{p}  ·  {'Septic' if pats[p]['septic'] else 'Non-septic'}")
    meta = pats[pid]
    st.markdown(ui.badge("Septic" if meta["septic"] else "Non-septic", TIER["High"] if meta["septic"] else TIER["Low"]),
                unsafe_allow_html=True)
    ui.info_rows({"Age": meta["age"], "Gender": meta["gender"], "ICU unit": meta["unit"],
                  "Stay in record": f"{meta['n_hours']} h"})
    st.caption("12 test patients of the main split, fixed seed. Not seen in training.")

p = hours[hours["patient_id"] == pid].reset_index(drop=True)
first, last = int(p["iculos"].iloc[0]), int(p["iculos"].iloc[-1])
st.session_state.setdefault("playing", False)
st.session_state.setdefault("icu_hour", last)
st.session_state.icu_hour = min(max(st.session_state.icu_hour, first), last)      # keep a linked hour inside the stay
if st.session_state.playing:                             # advance BEFORE the slider is drawn
    if st.session_state.icu_hour >= last:
        st.session_state.playing = False
    else:
        st.session_state.icu_hour += 1
now = st.session_state.icu_hour
i = now - first                                          # row index of the replay hour
row, seen = p.iloc[i], p.iloc[: i + 1]

ui.header("CTMF-Net · Early Sepsis Risk Monitor",
          "Hourly sepsis risk from ICU vital signs, labs and measurement patterns. Replay a stay to see what the model knew, and when.")

# ------------------------------------------------------------------ KPI row
onset = None if meta["onset_hour"] is None else meta["onset_hour"] + first
cols = st.columns(5)
with cols[0]:
    ui.kpi("Current risk", f"{row['risk']:.1%}",
           "above alert threshold" if row["risk"] >= cfg["threshold"] else f"threshold {cfg['threshold']:.1%}")
with cols[1]:
    ui.kpi("Risk tier", ui.tier_badge(tier_of(row["risk"]), large=True),
           f"Med ≥ {cfg['medium']:.1%} · High ≥ {cfg['high']:.1%}", value_is_html=True)
with cols[2]:
    n_alerts = int(seen["alert"].sum())
    ui.kpi("Alerts fired", f"{n_alerts}", f"of {int(p['alert'].sum())} in the whole stay")
with cols[3]:
    ui.kpi("Hours in ICU", f"{now} h", f"record: ICU hours {first}–{last}")
with cols[4]:
    lead = meta["lead_first_true_alert"]
    if onset is None:
        ui.kpi("Early warning", "No sepsis", f"{int(p['alert'].sum())} false alert(s) in this stay")
    elif lead is None:
        ui.kpi("Early warning", "Missed", "no alert in the useful window")
    elif onset - lead > now:
        ui.kpi("Early warning", "—", "no useful alert yet at this hour")
    elif lead >= 0:
        ui.kpi("Early warning", f"{lead} h early", "first useful alert, before onset")
    else:
        ui.kpi("Early warning", f"{-lead} h late", "first useful alert, after onset")

# ------------------------------------------------------------------ replay controls
with st.container(key="card_replay"):
    c1, c2, c3, c4 = st.columns([1.1, 1.2, 1.6, 6.1], vertical_alignment="center")
    c1.button("▶ Play", on_click=play, args=(first, last), type="primary", width="stretch",
              disabled=st.session_state.playing)
    c2.button("⏸ Pause", on_click=pause, width="stretch", disabled=not st.session_state.playing)
    speed = c3.segmented_control("Speed", list(SPEEDS), default="2×", key="speed", label_visibility="collapsed")
    c4.slider("Replay hour (ICU hour)", first, last, key="icu_hour", on_change=pause, label_visibility="collapsed")

# ------------------------------------------------------------------ risk over time
with st.container(key="card_risk"):
    ui.section("Sepsis risk over time",
               "Calibrated risk (Platt). Background = risk tier. Dots = alerts after prioritisation (6-h cooldown). "
               "Shaded column = the 6 h before onset, labelled septic in the data (shown for evaluation only).")
    st.plotly_chart(charts.risk_chart(p, i, meta, cfg), width="stretch", config=PLOTLY_CONFIG, theme=None)

# ------------------------------------------------------------------ vitals strip
cols = st.columns(5)
for col, (var, name, unit, normal) in zip(cols, VITAL_STRIP):
    with col, st.container(key=f"card_vital_{var}"):
        known = seen[var].dropna()
        if len(known):
            ago = now - int(seen.loc[known.index[-1], "iculos"])
            value, when = f"{known.iloc[-1]:.{1 if var == 'Temp' else 0}f} {unit}", "measured this hour" if ago == 0 else f"measured {ago} h ago"
        else:
            value, when = "—", "not measured yet"
        st.markdown(f'<div class="kpi-label">{name}</div><div style="font-size:20px;font-weight:700">{value}</div>'
                    f'<div class="kpi-sub">{when}</div>', unsafe_allow_html=True)
        st.plotly_chart(charts.sparkline(p, i, var, normal), width="stretch", config=PLOTLY_CONFIG, theme=None, key=f"spark_{var}")

# ------------------------------------------------------------------ measured + explanation
left, right = st.columns([3, 2])
with left, st.container(key="card_measured"):
    ui.section("What was measured", "CTMF-Net's missingness branch learns from these measurement patterns.")
    st.plotly_chart(charts.measured_heatmap(p, i, info["vitals"], info["labs"]), width="stretch", config=PLOTLY_CONFIG, theme=None)

with right:
    with st.container(key="card_shap"):
        done = [int(h) for h in meta["shap"] if int(h) + first <= now]       # never explain with future data
        if done:
            h = max(done)
            ui.section("Why this risk?", f"Top 5 inputs at ICU hour {h + first} (SHAP is precomputed at 3 hours per patient; "
                                         "the latest one up to now is shown).")
            st.plotly_chart(charts.shap_bar(meta["shap"][str(h)]), width="stretch", config=PLOTLY_CONFIG, theme=None)
            ui.muted("<b style='color:#DC2626'>Red</b> raises the risk, <b style='color:#2563EB'>blue</b> lowers it. "
                     "SHAP explains the raw model score; calibration keeps the same direction.")
        else:
            nxt = min(int(h) for h in meta["shap"]) + first
            ui.section("Why this risk?")
            ui.callout(f"The first explanation for this patient is at ICU hour {nxt}. Move the replay forward.")
    with st.container(key="card_gate"):
        g = float(row["gate"])
        ui.section("Which branch is the model listening to?", f"Fusion gate at ICU hour {now}")
        st.plotly_chart(charts.gate_gauge(g), width="stretch", config=PLOTLY_CONFIG, theme=None)
        lean = "clinical values (the numbers)" if g >= 0.5 else "measurement patterns (what was checked, and when)"
        strength = "slightly" if abs(g - 0.5) < 0.05 else "clearly"
        st.markdown(f"The model leans **{strength}** on **{lean}**: {g:.0%} clinical · {1 - g:.0%} patterns.")
        ui.muted("Across all test patients the gate mainly follows time in ICU, so it is not a sepsis detector by itself.")

ui.footer()

if st.session_state.playing:                              # next hour after a short pause
    time.sleep(SPEEDS.get(speed or "2×", 0.4))
    st.rerun()
