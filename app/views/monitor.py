"""Page 1, Patient Monitor: replay one ICU stay hour by hour, as a nurse would have seen it."""
import time

import streamlit as st

from components import charts, data, ui
from components.theme import LEVELS, LOWERS, PLOTLY_CONFIG, RAISES

VITAL_STRIP = [("HR", "Heart rate", "bpm", (60, 100)), ("MAP", "Mean BP (MAP)", "mmHg", (65, 105)),
               ("Temp", "Temperature", "°C", (36, 38)), ("Resp", "Resp. rate", "/min", (12, 20)),
               ("O2Sat", "O₂ saturation", "%", (94, 100))]
SPEEDS = {"1×": 0.8, "2×": 0.4, "4×": 0.15}             # seconds per replayed hour
DEFAULT = "p000765"                                     # septic, first useful alert 9 h before onset

info, hours = data.patients(), data.hours()
cfg, pats = info["settings"], info["patients"]
n_alerts = hours.groupby("patient_id")["alert"].sum().astype(int).to_dict()


# ------------------------------------------------------------------ patient list
def story(pid: str) -> tuple:
    """(sort key, short label): septic detected early (largest lead first), late, missed,
    then non-septic with false alarms (most first), then quiet stays."""
    m, lead = pats[pid], pats[pid]["lead_first_true_alert"]
    if m["septic"] and lead is not None and lead >= 0:
        return (0, -lead), f"Septic · alert {lead} h early"
    if m["septic"] and lead is not None:
        return (1, -lead), f"Septic · alert {-lead} h late"
    if m["septic"]:
        return (2, 0), "Septic · missed"
    if n_alerts[pid]:
        return (3, -n_alerts[pid]), f"Non-septic · {n_alerts[pid]} false alert{'s' if n_alerts[pid] > 1 else ''}"
    return (4, 0), "Non-septic · no alerts"


ORDER = sorted(pats, key=lambda p: story(p)[0])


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


# A link like ?patient=p119749&hour=150 opens that patient at that hour (handy for demos).
if "pid" not in st.session_state:
    if st.query_params.get("patient") in pats:
        st.session_state.pid = st.query_params["patient"]
        if st.query_params.get("hour", "").isdigit():
            st.session_state.icu_hour = int(st.query_params["hour"])
    else:
        st.session_state.pid = DEFAULT

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    pid = st.selectbox("Patient", ORDER, key="pid", on_change=stop_and_reset,
                       format_func=lambda p: f"{p} · {story(p)[1]}")
    meta = pats[pid]
    st.markdown(ui.badge("Septic" if meta["septic"] else "Non-septic",
                         LEVELS["High priority"] if meta["septic"] else LEVELS["Normal"]), unsafe_allow_html=True)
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
           "above alert threshold" if row["risk"] >= cfg["threshold"] else "below alert threshold")
with cols[1]:
    ui.kpi("Risk level", ui.level_badge(data.level(row["risk"], cfg), large=True),
           f"alert threshold {cfg['threshold']:.1%}", value_is_html=True)
with cols[2]:
    ui.kpi("Alerts fired", f"{int(seen['alert'].sum())}", f"of {n_alerts[pid]} in the whole stay")
with cols[3]:
    ui.kpi("Hours in ICU", f"{now} h", f"record: ICU hours {first}–{last}")
with cols[4]:
    lead = meta["lead_first_true_alert"]
    if onset is None:
        ui.kpi("Early warning", "No sepsis", f"{n_alerts[pid]} false alert(s) in this stay")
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
    c1, c2, c3, c4, c5 = st.columns([1.1, 1.2, 2.0, 4.3, 1.7], vertical_alignment="center")
    c1.button("▶ Play", on_click=play, args=(first, last), type="primary", width="stretch",
              disabled=st.session_state.playing)
    c2.button("⏸ Pause", on_click=pause, width="stretch", disabled=not st.session_state.playing)
    speed = c3.segmented_control("Speed", list(SPEEDS), default="2×", key="speed", label_visibility="collapsed")
    c4.slider("Replay hour (ICU hour)", first, last, key="icu_hour", on_change=pause, label_visibility="collapsed")
    live = '<span class="live"><span class="live-dot"></span>LIVE REPLAY</span><br>' if st.session_state.playing else ""
    c5.markdown(f'<div class="hour-label">{live}ICU hour <b>{now}</b> / {last}</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ risk over time
with st.container(key="card_risk"):
    ui.section("Sepsis risk over time",
               "Calibrated risk (Platt). Background = risk level. Dots = alerts after prioritisation (6-h cooldown). "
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
        st.markdown(f'<div class="kpi-label">{name}</div><div class="vital-value">{value}</div>'
                    f'<div class="kpi-sub">{when}</div>', unsafe_allow_html=True)
        st.plotly_chart(charts.sparkline(p, i, var, normal), width="stretch", config=PLOTLY_CONFIG, theme=None, key=f"spark_{var}")

# ------------------------------------------------------------------ measured + explanation
left, right = st.columns([3, 2])
with left, st.container(key="card_measured"):
    ui.section("What was measured", "CTMF-Net's missingness branch learns from these measurement patterns. "
                                    "Dimmed names were never measured for this patient.")
    st.plotly_chart(charts.measured_heatmap(p, i, info["vitals"], info["labs"], height=870), width="stretch",
                    config=PLOTLY_CONFIG, theme=None)

with right:
    with st.container(key="card_shap"):
        done = [int(h) for h in meta["shap"] if int(h) + first <= now]       # never explain with future data
        if done:
            h = max(done)
            ui.section("Why this risk?", f"Top 5 inputs at ICU hour {h + first} (SHAP is precomputed at 3 hours per patient; "
                                         "the latest one up to now is shown).")
            st.plotly_chart(charts.shap_bar(meta["shap"][str(h)]), width="stretch", config=PLOTLY_CONFIG, theme=None)
            ui.muted(f"<b style='color:{RAISES}'>Red</b> raises the risk, <b style='color:{LOWERS}'>blue</b> lowers it. "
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
        strength = "slightly" if abs(g - 0.5) < 0.10 else "clearly"
        st.markdown(f"The model leans **{strength}** on **{lean}**: {g:.0%} clinical · {1 - g:.0%} patterns.")
        ui.muted("Across all test patients the gate mainly follows time in ICU, so it is not a sepsis detector by itself.")

ui.footer()

if st.session_state.playing:                              # next hour after a short pause
    time.sleep(SPEEDS.get(speed or "2×", 0.4))
    st.rerun()
