"""Load the precomputed demo data (app/demo_data/, made by app/precompute_demo.py) once,
and turn feature codes into words a clinician can read."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parents[1] / "demo_data"

NAMES = {
    "HR": "Heart rate", "O2Sat": "O₂ saturation", "Temp": "Temperature", "SBP": "Systolic BP", "MAP": "Mean arterial pressure",
    "DBP": "Diastolic BP", "Resp": "Respiratory rate", "EtCO2": "End-tidal CO₂", "BaseExcess": "Base excess",
    "HCO3": "Bicarbonate", "FiO2": "FiO₂", "pH": "pH", "PaCO2": "PaCO₂", "SaO2": "SaO₂", "AST": "AST",
    "BUN": "BUN (urea)", "Alkalinephos": "Alk. phosphatase", "Calcium": "Calcium", "Chloride": "Chloride",
    "Creatinine": "Creatinine", "Bilirubin_direct": "Bilirubin (direct)", "Glucose": "Glucose", "Lactate": "Lactate",
    "Magnesium": "Magnesium", "Phosphate": "Phosphate", "Potassium": "Potassium", "Bilirubin_total": "Bilirubin (total)",
    "TroponinI": "Troponin I", "Hct": "Haematocrit", "Hgb": "Haemoglobin", "PTT": "PTT", "WBC": "White cells (WBC)",
    "Fibrinogen": "Fibrinogen", "Platelets": "Platelets", "Age": "Age", "Gender": "Gender",
    "Unit1": "ICU type: medical", "Unit2": "ICU type: surgical", "HospAdmTime": "Hospital-to-ICU time",
    "ICULOS": "Hours in ICU", "lab_count": "Labs measured so far",
}
SUFFIX = {"gap": "time since measured", "mask": "measured now", "delta": "change", "max": "highest so far",
          "min": "lowest so far", "mean3h": "3-h average", "std3h": "3-h variability", "diff3h": "3-h trend"}


def pretty(feature: str) -> str:
    """'FiO2_gap' -> 'FiO₂ · time since measured'."""
    if feature in NAMES:
        return NAMES[feature]
    base, _, suffix = feature.rpartition("_")
    return f"{NAMES.get(base, base)} · {SUFFIX.get(suffix, suffix)}"


@st.cache_data
def hours() -> pd.DataFrame:
    return pd.read_parquet(DATA / "hours.parquet")


@st.cache_data
def patients() -> dict:
    return json.loads((DATA / "patients.json").read_text())


@st.cache_data
def summary() -> dict:
    return json.loads((DATA / "summary.json").read_text())


def level(risk: float, cfg: dict) -> str:
    """Risk level of one hour. Below the alert threshold no alert is possible ("Normal")."""
    if risk >= cfg["high"]:
        return "High priority"
    if risk >= cfg["medium"]:
        return "Medium priority"
    return "Low priority" if risk >= cfg["threshold"] else "Normal"
