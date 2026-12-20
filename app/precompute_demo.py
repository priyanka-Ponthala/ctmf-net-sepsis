"""Precompute everything the dashboard shows, so the app itself never runs the model.

  python app/precompute_demo.py        (from the project root, ~3 min, low CPU)

Picks 12 TEST patients of the main split (fixed seed): 6 septic with different lead
times (one of them missed) and 6 non-septic (3 with false alarms, 3 quiet), each >= 24 h.
For them only, it reruns clean CTMF-Net to get the gate, reuses the saved calibrated
risks and the alert rule of src/alerts.py, and runs SHAP at 3 hours per patient.
Also 10-bin reliability tables (before/after Platt) for the calibration chart.
Writes app/demo_data/: hours.parquet, patients.json, summary.json.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                        # read-only use of src/

import numpy as np
import pandas as pd
import shap
import torch

from src.alerts import add_timing, prioritize
from src.dataset import PatientDataset, collate
from src.evaluate import expected_calibration_error
from src.explain import FEATURES, LastHourRisk, load_model, sequence
from src.preprocess import LABS, PROC, SIGNALS, VITALS

RUN, SCENARIO, SEED = "ctmf_net_lr5e-4_ema_clean", "main", 42
OUT = ROOT / "app" / "demo_data"
DISPLAY_VITALS = ["HR", "MAP", "Temp", "Resp", "O2Sat"]
MIN_HOURS = 24
MODELS = {"logistic_clean": "Logistic Regression", "xgboost_clean": "XGBoost",
          "gru_d_lr5e-4_ema_clean": "GRU-D", RUN: "CTMF-Net", "ens_ctmf_xgb_clean": "CTMF-Net + XGBoost"}


def alert_settings() -> dict:
    """Threshold, tier cut-offs, K and delta exactly as src.alerts chose them on validation."""
    row = pd.read_csv(ROOT / "results" / f"alerts_{RUN}_{SCENARIO}.csv").iloc[0]
    return {k: float(row[k]) for k in ("threshold", "medium", "high", "K", "delta")}


def scored_test(cfg: dict) -> pd.DataFrame:
    """Saved calibrated test risks + alert stream + tiers (no new inference)."""
    df = add_timing(pd.read_parquet(ROOT / "results" / "predictions" / f"{RUN}_{SCENARIO}_test_platt.parquet"))
    df["alert"] = prioritize(df, cfg["threshold"], cfg["high"], int(cfg["K"]), cfg["delta"])
    df["tier"] = np.select([df["prob"] >= cfg["high"], df["prob"] >= cfg["medium"]], ["High", "Medium"], "Low")
    return df


def pick_patients(df: pd.DataFrame) -> tuple:
    """6 septic (lead-time spread + 1 missed) and 6 non-septic (3 false alarms, 3 quiet)."""
    rng = np.random.default_rng(SEED)
    per = df.groupby("patient_id").agg(n=("hour", "size"), septic=("label", "max"),
                                       first_label=("hour", lambda h: np.nan))
    first = df[df["label"] == 1].groupby("patient_id")["hour"].min()
    per["first_label"] = first
    true_alerts = df[df["alert"] & df["useful"]]
    per["lead"] = true_alerts.groupby("patient_id")["lead"].max()           # first true alert
    per["alerts"] = df.groupby("patient_id")["alert"].sum()
    long = per[per["n"] >= MIN_HOURS]
    # Septic: onset after at least 12 h of data, so the replay has a "before".
    sep = long[(long["septic"] == 1) & (long["first_label"] >= 12)]
    found = sep[sep["lead"].notna()].sort_values("lead")
    idx = np.unique(np.round(np.linspace(0, len(found) - 1, 5)).astype(int))
    septic = list(found.index[idx]) + list(rng.choice(sep[sep["lead"].isna()].index, 1))
    non = long[long["septic"] == 0]
    noisy = list(rng.choice(non[non["alerts"] > 0].index, 3, replace=False))
    quiet = list(rng.choice(non[non["alerts"] == 0].index, 3, replace=False))
    return septic, noisy + quiet, per


@torch.no_grad()
def gate_and_check(model, ds, ids: list, df: pd.DataFrame) -> dict:
    """Rerun CTMF-Net on the chosen patients only; returns {pid: gate per hour}.
    Gate direction (src/models/ctmf_net.py): h = g*h_c + (1-g)*h_m -> g = 1 trusts clinical values."""
    where = {pid: i for i, pid in enumerate(ds.patient_ids)}
    batch = collate([ds[where[p]] for p in ids])
    logits, gate = model(batch, return_gate=True)
    out = {}
    for k, pid in enumerate(ids):
        n = int(batch["pad_mask"][k].sum())
        saved = df.loc[df["patient_id"] == pid, "prob_raw"].to_numpy()
        assert np.allclose(torch.sigmoid(logits[k, :n]).numpy(), saved, atol=1e-4), pid   # same model, same risks
        out[pid] = gate[k, :n].mean(-1).numpy()
    return out


def shap_at(model, ds, train_ds, pid: str, hours: list, n_bg: int = 50) -> dict:
    """Top-5 SHAP inputs for the risk at each given hour (history up to that hour only)."""
    rng, risk = np.random.default_rng(SEED), LastHourRisk(model)
    i = int(np.flatnonzero(ds.patient_ids == pid)[0])
    out = {}
    for h in hours:
        T = h + 1
        x = sequence(ds, i)[:T][None]
        long_enough = np.flatnonzero(train_ds.lengths >= T)                 # few training stays are very long
        pool = rng.choice(long_enough, min(n_bg, len(long_enough)), replace=False)
        bg = torch.stack([sequence(train_ds, j)[:T] for j in pool])
        sv = shap.GradientExplainer(risk, bg, batch_size=50).shap_values(x, nsamples=200, rseed=SEED)
        total = pd.Series(np.asarray(sv).reshape(T, len(FEATURES)).sum(0), FEATURES)
        top = total.reindex(total.abs().sort_values(ascending=False).index[:5])
        out[str(h)] = [{"feature": f, "value": round(float(v), 5)} for f, v in top.items()]
    return out


def model_summary() -> dict:
    """Test metrics of the 5 models (last row per model and scenario in runs.csv)."""
    runs = pd.read_csv(ROOT / "results" / "runs.csv").drop_duplicates(["model", "scenario"], keep="last")
    cols = ["auroc", "auroc_lo", "auroc_hi", "auprc", "auprc_lo", "auprc_hi", "f1",
            "utility", "utility_lo", "utility_hi", "precision", "recall"]
    out = {}
    for scen in ("main", "cross_hospital"):
        rows = runs[(runs["scenario"] == scen) & runs["model"].isin(MODELS)].set_index("model")
        out[scen] = [{"run": m, "name": MODELS[m], **rows.loc[m, cols].astype(float).round(4).to_dict()}
                     for m in MODELS if m in rows.index]
    return out


def results_tables() -> dict:
    """Alert burden, gate and global SHAP tables, per scenario."""
    out = {"alerts": {}, "gate": {}, "shap": {}}
    for scen in ("main", "cross_hospital"):
        out["alerts"][scen] = {name: pd.read_csv(ROOT / "results" / f"alerts_{run}_{scen}.csv").round(4).to_dict("records")
                               for run, name in ((RUN, "CTMF-Net"), ("xgboost_clean", "XGBoost"))}
        out["gate"][scen] = pd.read_csv(ROOT / "results" / f"gate_{RUN}_{scen}.csv").round(4).to_dict("records")
        out["shap"][scen] = pd.read_csv(ROOT / "results" / f"shap_{RUN}_{scen}.csv").round(6).to_dict("records")
    return out


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict:
    """10 equal-count groups of hours: mean predicted risk, observed sepsis rate, number of hours.
    (Equal-count, because after calibration almost all hours fall into one equal-width bin.)"""
    groups = pd.qcut(p, bins, labels=False, duplicates="drop")
    table = pd.DataFrame({"pred": p, "obs": y, "g": groups}).groupby("g").agg(
        pred=("pred", "mean"), obs=("obs", "mean"), n=("obs", "size"))
    return {"pred": table["pred"].round(6).tolist(), "obs": table["obs"].round(6).tolist(),
            "n": table["n"].astype(int).tolist(), "ece": round(expected_calibration_error(y, p), 4)}


def calibration_tables() -> dict:
    """Before (raw score) and after Platt, from the saved calibrated TEST predictions (read-only)."""
    out = {}
    for scen in ("main", "cross_hospital"):
        out[scen] = {}
        for run, name in ((RUN, "CTMF-Net"), ("xgboost_clean", "XGBoost")):
            d = pd.read_parquet(ROOT / "results" / "predictions" / f"{run}_{scen}_test_platt.parquet")
            y = d["label"].to_numpy(int)
            out[scen][name] = {"before": reliability(y, d["prob_raw"].to_numpy(float)),
                               "after": reliability(y, d["prob"].to_numpy(float))}
    return out


def main() -> None:
    torch.set_num_threads(4)
    cfg = alert_settings()
    df = scored_test(cfg)
    septic, non, per = pick_patients(df)
    ids = septic + non
    print("septic:", septic, "\nnon-septic:", non)

    model = load_model(RUN, SCENARIO)
    ds = PatientDataset(SCENARIO, "test")
    gates = gate_and_check(model, ds, ids, df)

    raw = pd.read_parquet(PROC / "all_patients.parquet",
                          columns=["patient_id", "hour", "ICULOS", "Age", "Gender", "Unit1", "Unit2"] + DISPLAY_VITALS)
    raw = raw[raw["patient_id"].isin(ids)]
    where = {pid: i for i, pid in enumerate(ds.patient_ids)}
    frames, meta = [], {}
    train_ds = PatientDataset(SCENARIO, "train")                              # SHAP background pool
    for pid in ids:
        p = df[df["patient_id"] == pid].reset_index(drop=True)
        s, e = ds.slices[where[pid]]
        masks = pd.DataFrame(ds.arrays["masks"][s:e].astype(np.uint8), columns=[f"mask_{v}" for v in SIGNALS])
        r = raw[raw["patient_id"] == pid].sort_values("hour").reset_index(drop=True)
        frames.append(pd.concat([p[["patient_id", "hour", "label"]].assign(
            iculos=r["ICULOS"].astype(int), risk=p["prob"].round(5), alert=p["alert"], tier=p["tier"],
            gate=gates[pid].round(4)), r[DISPLAY_VITALS], masks], axis=1))

        n, peak = len(p), int(p["prob"].idxmax())
        hours = sorted({round(0.33 * (n - 1)), round(0.66 * (n - 1)), peak})
        if len(hours) < 3:
            hours = sorted(set(hours) | {n - 1})
        first_label = per.loc[pid, "first_label"]
        unit = "MICU" if r["Unit1"].iloc[0] == 1 else "SICU" if r["Unit2"].iloc[0] == 1 else "Unknown"
        alert_hours = p.loc[p["alert"], "hour"]
        meta[pid] = {
            "septic": bool(per.loc[pid, "septic"]), "n_hours": n,
            "age": int(r["Age"].iloc[0]), "gender": "Male" if r["Gender"].iloc[0] == 1 else "Female", "unit": unit,
            "first_label_hour": None if np.isnan(first_label) else int(first_label),
            "onset_hour": None if np.isnan(first_label) else int(first_label) + 6,      # t_sepsis, as in the official score
            "first_alert_hour": int(alert_hours.min()) if len(alert_hours) else None,
            "lead_first_true_alert": None if np.isnan(per.loc[pid, "lead"]) else int(per.loc[pid, "lead"]),
            "shap": shap_at(model, ds, train_ds, pid, hours)}
        print(f"  {pid}: {n} h, septic {meta[pid]['septic']}, lead {meta[pid]['lead_first_true_alert']}, SHAP hours {hours}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(OUT / "hours.parquet", index=False)
    (OUT / "patients.json").write_text(json.dumps({"settings": cfg, "vitals": VITALS, "labs": LABS,
                                                   "patients": meta}, indent=1))
    summary = {"run": RUN, "settings": cfg, "models": model_summary(), **results_tables(),
               "calibration": calibration_tables()}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print("Saved", *sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
