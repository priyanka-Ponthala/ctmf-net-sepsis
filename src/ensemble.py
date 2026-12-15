"""Ensemble: average the risks of a sequence model and XGBoost.

Two models that make DIFFERENT mistakes can be better together than alone.
  1. Platt-calibrate both models (fitted on validation), so both speak in real risk.
  2. risk = w * sequence model + (1 - w) * XGBoost
  3. w from {0, 0.1, ..., 1} by validation AUPRC, threshold by validation Utility.
  4. Score the test set once (save_run adds a row to results/runs.csv).
w = 0 means XGBoost alone, w = 1 the sequence model alone, so "no gain" is a possible answer.

Run from project root:  python -m src.ensemble
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.calibrate import fit_calibrator, load_predictions
from src.evaluate import RUNS_CSV, choose_threshold, save_run

PAIRS = {"ens_ctmf_xgb_clean": ("ctmf_net_lr5e-4_ema_clean", "xgboost_clean"),
         "ens_grud_xgb_clean": ("gru_d_lr5e-4_ema_clean", "xgboost_clean")}
KEY = ["patient_id", "hour"]


def calibrated(run: str, scenario: str) -> dict:
    """Validation and test predictions with Platt-calibrated risks."""
    parts = {p: load_predictions(run, scenario, p) for p in ("val", "test")}
    platt = fit_calibrator(parts["val"]["label"], parts["val"]["prob"])
    return {p: df.assign(prob=platt(df["prob"])) for p, df in parts.items()}


def pair_up(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Match the two models hour by hour (their files are in a different patient order)."""
    both = a.merge(b.drop(columns="label"), on=KEY, suffixes=("_a", "_b"), validate="one_to_one")
    assert len(both) == len(a) == len(b)
    return both.sort_values(KEY).reset_index(drop=True)


def mix(both: pd.DataFrame, w: float) -> pd.DataFrame:
    return both[KEY + ["label"]].assign(prob=w * both["prob_a"] + (1 - w) * both["prob_b"])


def run(name: str, scenario: str, n_boot: int) -> None:
    run_a, run_b = PAIRS[name]
    a, b = calibrated(run_a, scenario), calibrated(run_b, scenario)
    val, test = (pair_up(a[p], b[p]) for p in ("val", "test"))

    weights = np.round(np.arange(0, 1.01, 0.1), 1)
    scores = [average_precision_score(val["label"], mix(val, w)["prob"]) for w in weights]
    w = float(weights[int(np.argmax(scores))])
    print(f"[{name} | {scenario}] validation AUPRC per w: "
          + "  ".join(f"{x:.1f}:{s:.4f}" for x, s in zip(weights, scores)) + f"  -> w = {w}")

    val_mix = mix(val, w)
    # Calibrated risks are small, so candidate thresholds are validation percentiles, not 0.01..0.99.
    grid = np.unique(np.quantile(val_mix["prob"], np.linspace(0.50, 0.995, 100)))
    threshold, val_utility = choose_threshold(val_mix, grid)
    settings = {"models": [run_a, run_b], "w": w, "val_auprc": round(max(scores), 4), "calibration": "platt"}
    save_run(name, scenario, settings, threshold, mix(test, w), val_mix, n_boot)
    print(f"  threshold {threshold:.4f} (val Utility {val_utility:.4f})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()
    for scenario in ("main", "cross_hospital"):
        for name in PAIRS:
            run(name, scenario, args.n_boot)

    runs = pd.read_csv(RUNS_CSV)
    show = list(dict.fromkeys(m for pair in PAIRS.values() for m in pair)) + list(PAIRS)
    cols = ["model", "auroc", "auroc_lo", "auroc_hi", "auprc", "auprc_lo", "auprc_hi",
            "utility", "utility_lo", "utility_hi", "precision", "recall", "ece"]
    for scenario in ("main", "cross_hospital"):
        table = runs[(runs["scenario"] == scenario) & runs["model"].isin(show)]
        print(f"\n== {scenario} | TEST ==\n{table[cols].to_string(index=False)}")


if __name__ == "__main__":
    main()
