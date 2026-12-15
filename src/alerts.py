"""Alert burden: what would a nurse actually see, with and without prioritization?

  every_hour   alert at every hour where calibrated risk >= threshold
  prioritized  after an alert stay quiet for K hours, UNLESS the risk has risen by
               delta since the last alert, or crosses the critical level

True alert = septic patient, inside [t_sepsis - 12, t_sepsis + 3]; all others are false.
t_sepsis = first labelled hour + 6 (labels start 6 h early, as in the official score).
Threshold, tiers, K and delta are chosen on VALIDATION; the test set is scored once.

Run from project root (after src.calibrate):
    python -m src.alerts --run logistic_clean --scenario main
"""
import argparse

import numpy as np
import pandas as pd

from src.calibrate import fit_calibrator, load_predictions
from src.evaluate import DT_EARLY, DT_LATE, DT_OPTIMAL, ROOT, choose_threshold, utility_score

K_GRID, DELTA_GRID = [3, 6, 9, 12], [0.05, 0.10, 0.20]
KEEP_EARLY = 0.95     # prioritization must keep >= 95% of the baseline's >= 6 h early detections


# -------------------------------------------------------------------- rules
def add_timing(df: pd.DataFrame) -> pd.DataFrame:
    """Add lead = hours until t_sepsis (NaN for non-septic) and useful = inside the window."""
    df = df.sort_values(["patient_id", "hour"]).reset_index(drop=True)
    onset = df[df["label"] == 1].groupby("patient_id")["hour"].min() - DT_OPTIMAL   # -(-6) = + 6 h
    df["lead"] = df["patient_id"].map(onset) - df["hour"]
    df["useful"] = df["lead"].between(-DT_LATE, -DT_EARLY)                          # -3 .. 12
    return df


def prioritize(df: pd.DataFrame, threshold: float, critical: float, K: int = 6, delta: float = 0.10) -> np.ndarray:
    """True where the prioritized rule alerts. Walks forward in time, so it is causal."""
    fired = np.zeros(len(df), bool)
    above = np.flatnonzero(df["prob"] >= threshold)           # only these hours can alert
    pids, hours, risks = (df[c].to_numpy()[above] for c in ("patient_id", "hour", "prob"))
    last_pid = last_hour = last_risk = None
    for i, pid, hour, risk in zip(above, pids, hours, risks):
        if (pid != last_pid                                   # first alert of this patient
                or hour - last_hour >= K                      # cooldown is over
                or risk - last_risk >= delta                  # clearly worse than at the last alert
                or last_risk < critical <= risk):             # newly critical
            fired[i] = True
            last_pid, last_hour, last_risk = pid, hour, risk
    return fired


# ------------------------------------------------------------------ metrics
def burden(df: pd.DataFrame, fired: np.ndarray) -> dict:
    """Workload and benefit of one alert stream."""
    alerts = df[fired]
    true = alerts[alerts["useful"]]
    n_false = len(alerts) - len(true)
    n_septic = df.loc[df["label"] == 1, "patient_id"].nunique()
    lead = true.groupby("patient_id")["lead"].max()           # first TRUE alert of each septic patient
    return {
        "alerts": len(alerts),
        "alerts_per_1000h": 1000 * len(alerts) / len(df),
        "false_per_true": n_false / len(true) if len(true) else np.nan,
        "false_per_patient_hour": n_false / len(df),
        "repeated_alert_rate": alerts["patient_id"].duplicated().mean(),   # not the patient's first alert
        "septic_detected": len(lead) / n_septic,              # patient-level sensitivity
        "septic_early_3h": (lead >= 3).sum() / n_septic,
        "septic_early_6h": (lead >= 6).sum() / n_septic,
        "median_lead_h": lead.median(),
        "utility": utility_score(df.assign(prob=fired.astype(float)), 0.5),
    }


def tier_table(df: pd.DataFrame, fired: np.ndarray, medium: float, high: float) -> pd.DataFrame:
    """How many alerts fall in each tier, and how often they are true."""
    alerts = df[fired]
    tier = pd.cut(alerts["prob"], [-np.inf, medium, high, np.inf], right=False, labels=["low", "medium", "high"])
    return alerts.groupby(tier, observed=False)["useful"].agg(alerts="size", true_share="mean")


# ------------------------------------------------------- choices on validation
def choose_rule(val: pd.DataFrame, threshold: float, critical: float) -> tuple:
    """Fewest alerts among settings that keep KEEP_EARLY of the baseline's early detections.
    (Not Utility: it pays for repeating an alert every hour, so it always prefers more alerts.)"""
    target = KEEP_EARLY * burden(val, (val["prob"] >= threshold).to_numpy())["septic_early_6h"]
    grid = pd.DataFrame([{"K": K, "delta": d, **burden(val, prioritize(val, threshold, critical, K, d))}
                         for K in K_GRID for d in DELTA_GRID])
    print(f"\nValidation grid (need septic_early_6h >= {target:.3f}):")
    print(grid[["K", "delta", "alerts_per_1000h", "false_per_true", "septic_detected",
                "septic_early_6h", "utility"]].round(3).to_string(index=False))
    ok = grid[grid["septic_early_6h"] >= target]
    best = (ok if len(ok) else grid.nlargest(1, "septic_early_6h")).nsmallest(1, "alerts").iloc[0]
    return int(best["K"]), float(best["delta"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name, e.g. logistic_clean")
    ap.add_argument("--scenario", default="main", choices=["main", "cross_hospital"])
    ap.add_argument("--method", default="platt", choices=["platt", "isotonic"])
    args = ap.parse_args()
    val, test = (add_timing(load_predictions(args.run, args.scenario, part, f"_{args.method}"))
                 for part in ("val", "test"))

    # Same 0.01..0.99 grid as evaluate.py, translated to calibrated risk -> same alerts as in runs.csv.
    calibrate = fit_calibrator(val["label"], val["prob_raw"], args.method)
    threshold, _ = choose_threshold(val, calibrate(np.arange(0.01, 1.00, 0.01).round(2)))
    # Tiers: of the validation hours above the threshold, lowest 50% / next 40% / top 10%.
    medium, high = val.loc[val["prob"] >= threshold, "prob"].quantile([0.5, 0.9])
    K, delta = choose_rule(val, threshold, critical=high)
    print(f"\nChosen on validation: threshold {threshold:.4f} | medium >= {medium:.4f} | "
          f"high (= critical) >= {high:.4f} | K = {K} h | delta = {delta}")

    streams = {"every_hour": (test["prob"] >= threshold).to_numpy(),
               "prioritized": prioritize(test, threshold, high, K, delta)}
    table = pd.DataFrame({name: burden(test, fired) for name, fired in streams.items()})
    print(f"\n== {args.run} | {args.scenario} | TEST ==\n{table.round(3).to_string()}")
    print(f"\nTiers of the prioritized alerts:\n"
          f"{tier_table(test, streams['prioritized'], medium, high).round(3).to_string()}")

    extra = "" if args.method == "platt" else f"_{args.method}"
    path = ROOT / "results" / f"alerts_{args.run}_{args.scenario}{extra}.csv"
    settings = {"threshold": threshold, "medium": medium, "high": high, "K": K, "delta": delta}
    table.T.rename_axis("rule").assign(**settings).round(4).to_csv(path)
    print(f"Saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
