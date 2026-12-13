"""The single examiner: every model is scored by these functions.

Input everywhere: a predictions table with columns
    patient_id, hour, label (0/1), prob (predicted risk 0..1)

Utility Score uses the OFFICIAL PhysioNet function (compute_prediction_utility)
and the same normalisation as evaluate_sepsis_score():
    (observed - inaction) / (best - inaction),   each summed over patients.
Because that total is a SUM over patients, we compute each patient's three
utilities once; bootstrap resamples then just re-add them (fast and exact).
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.evaluate_sepsis_score import compute_prediction_utility

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "results" / "predictions"
RUNS_CSV = ROOT / "results" / "runs.csv"
SEED = 42
DT_EARLY, DT_OPTIMAL, DT_LATE = -12, -6, 3   # official challenge constants


def prediction_table(df: pd.DataFrame, prob) -> pd.DataFrame:
    """Standard predictions table from a load_split()/load_flat() frame and its risks."""
    return pd.DataFrame({"patient_id": df["patient_id"], "hour": df["hour"],
                         "label": df["SepsisLabel"].astype(int), "prob": prob})


# ------------------------------------------------------------------ utility
def _patients(pred: pd.DataFrame) -> list:
    """List of (labels, probs) arrays per patient, in time order."""
    pred = pred.sort_values(["patient_id", "hour"])
    return [(g["label"].to_numpy(int), g["prob"].to_numpy(float))
            for _, g in pred.groupby("patient_id", sort=True)]


def _utility(labels, preds) -> float:
    # Inputs are 0/1 arrays we build ourselves, so the official per-element checks are skipped (speed).
    return compute_prediction_utility(labels, preds, check_errors=False)


def _reference_utilities(patients: list) -> tuple:
    """Per-patient 'best' and 'inaction' utilities, built exactly as in
    evaluate_sepsis_score() (lines 137-149 of the official script)."""
    best, inaction = [], []
    for labels, _ in patients:
        n = len(labels)
        best_pred = np.zeros(n, int)
        if labels.any():
            t_sepsis = np.argmax(labels) - DT_OPTIMAL
            best_pred[max(0, t_sepsis + DT_EARLY): min(t_sepsis + DT_LATE + 1, n)] = 1
        best.append(_utility(labels, best_pred))
        inaction.append(_utility(labels, np.zeros(n, int)))
    return np.array(best), np.array(inaction)


def _observed_utilities(patients: list, threshold: float) -> np.ndarray:
    return np.array([_utility(labels, (probs >= threshold).astype(int)) for labels, probs in patients])


def _normalise(observed, best, inaction, weights=None) -> float:
    w = np.ones(len(observed)) if weights is None else weights
    obs, b, ina = (w * observed).sum(), (w * best).sum(), (w * inaction).sum()
    return float((obs - ina) / (b - ina))


def utility_score(pred: pd.DataFrame, threshold: float) -> float:
    """Normalised PhysioNet Utility Score of alerts = prob >= threshold."""
    patients = _patients(pred)
    best, inaction = _reference_utilities(patients)
    return _normalise(_observed_utilities(patients, threshold), best, inaction)


def choose_threshold(val_pred: pd.DataFrame, grid=np.round(np.arange(0.01, 1.00, 0.01), 2)) -> tuple:
    """Threshold that maximises Utility on VALIDATION. Returns (threshold, utility)."""
    patients = _patients(val_pred)
    best, inaction = _reference_utilities(patients)          # do not depend on threshold
    scores = [_normalise(_observed_utilities(patients, t), best, inaction) for t in grid]
    i = int(np.argmax(scores))
    return float(grid[i]), float(scores[i])


# ------------------------------------------------------------------ metrics
def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    """Weighted mean |predicted risk - observed rate| over 10 equal-width bins."""
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.any():
            ece += in_bin.mean() * abs(p[in_bin].mean() - y[in_bin].mean())
    return float(ece)


def compute_metrics(pred: pd.DataFrame, threshold: float) -> dict:
    """All hourly metrics at one threshold (Utility is per patient, as officially defined)."""
    y, p = pred["label"].to_numpy(int), pred["prob"].to_numpy(float)
    alert = p >= threshold
    tp, fp = int((alert & (y == 1)).sum()), int((alert & (y == 0)).sum())
    fn, tn = int((~alert & (y == 1)).sum()), int((~alert & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p),
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "utility": utility_score(pred, threshold),
        "ece": expected_calibration_error(y, p), "brier": float(np.mean((p - y) ** 2)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def bootstrap_ci(pred: pd.DataFrame, threshold: float, n_boot: int = 1000, seed: int = SEED) -> dict:
    """Patient-level bootstrap 95% CIs for AUROC, AUPRC and Utility.
    Resampling patients = giving each patient a weight (how often it was drawn)."""
    pred = pred.sort_values(["patient_id", "hour"]).reset_index(drop=True)
    # Same groupby as _patients(), so patient k here is patient k in the utility arrays.
    pid_codes = pred.groupby("patient_id", sort=True).ngroup().to_numpy()
    n_pat = pid_codes.max() + 1
    y, p = pred["label"].to_numpy(int), pred["prob"].to_numpy(float)

    patients = _patients(pred)
    best, inaction = _reference_utilities(patients)
    observed = _observed_utilities(patients, threshold)

    rng = np.random.default_rng(seed)
    out = {"auroc": [], "auprc": [], "utility": []}
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, n_pat, n_pat), minlength=n_pat)
        w = counts[pid_codes]                                # row weight = times its patient was drawn
        if y[w > 0].min() == y[w > 0].max():                 # need both classes
            continue
        out["auroc"].append(roc_auc_score(y, p, sample_weight=w))
        out["auprc"].append(average_precision_score(y, p, sample_weight=w))
        out["utility"].append(_normalise(observed, best, inaction, counts))
    return {f"{k}_ci": (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in out.items()}


# --------------------------------------------------------------------- save
def save_run(model: str, scenario: str, settings: dict, threshold: float,
             test_pred: pd.DataFrame, val_pred: pd.DataFrame = None, n_boot: int = 1000,
             runs_csv: Path = RUNS_CSV) -> dict:
    """Save predictions (git-ignored) and append one row of TEST metrics to runs.csv
    (quick test runs pass a different runs_csv so they never mix with real experiments)."""
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    for part, df in [("test", test_pred), ("val", val_pred)]:
        if df is not None:
            df.to_parquet(PRED_DIR / f"{model}_{scenario}_{part}.parquet", index=False)

    metrics = compute_metrics(test_pred, threshold)
    metrics.update(bootstrap_ci(test_pred, threshold, n_boot))
    row = {"date": datetime.now().strftime("%Y-%m-%d %H:%M"), "model": model, "scenario": scenario,
           "settings": json.dumps(settings), "threshold": threshold, "n_boot": n_boot}
    for k, v in metrics.items():
        if k.endswith("_ci"):
            row[k.replace("_ci", "_lo")], row[k.replace("_ci", "_hi")] = round(v[0], 4), round(v[1], 4)
        else:
            row[k] = round(v, 4) if isinstance(v, float) else v
    runs_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(runs_csv, mode="a", header=not runs_csv.exists(), index=False)
    return metrics
