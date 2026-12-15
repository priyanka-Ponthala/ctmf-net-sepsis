"""Calibration: turn model scores into risks that mean what they say.

Balanced class weights and focal loss push scores up: a score of 0.5 may really mean
a 3% chance of sepsis. Calibration learns the score -> real risk mapping on
VALIDATION patients and applies it unchanged to the test patients.
  platt     logistic regression on logit(score): only 2 numbers (slope, intercept)
  isotonic  free-form increasing step curve: more flexible, easier to overfit

Run from project root:  python -m src.calibrate --run logistic_clean --scenario main
Reads  results/predictions/<run>_<scenario>_{val,test}.parquet
Saves  the same names + _<method> (prob = calibrated, prob_raw = original) and a
       reliability diagram in results/figures/.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from src.evaluate import PRED_DIR, ROOT, expected_calibration_error


def load_predictions(run: str, scenario: str, part: str, suffix: str = "") -> pd.DataFrame:
    return pd.read_parquet(PRED_DIR / f"{run}_{scenario}_{part}{suffix}.parquet")


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)        # avoid log(0)
    return np.log(p / (1 - p))


def fit_calibrator(y, p, method: str = "platt"):
    """Fit on validation labels/scores. Returns a function: raw scores -> calibrated risks."""
    if method == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip").fit(np.asarray(p, float), y)
        return lambda q: iso.predict(np.asarray(q, float))
    lr = LogisticRegression(C=1e6).fit(logit(p)[:, None], y)  # huge C = practically no regularisation
    print(f"Platt: risk = sigmoid({lr.coef_[0, 0]:.3f} * logit(score) + {lr.intercept_[0]:.3f})")
    return lambda q: lr.predict_proba(logit(q)[:, None])[:, 1]


def quality(y, p) -> dict:
    return {"ECE": expected_calibration_error(y, p), "Brier": float(np.mean((p - y) ** 2)),
            "AUROC": roc_auc_score(y, p), "AUPRC": average_precision_score(y, p),
            "mean risk": float(p.mean()), "observed rate": float(y.mean())}


def plot_reliability(y, panels: dict, title: str, path) -> None:
    """One panel per version. Dots = 10 equal-COUNT groups of hours (equal-width bins would put
    nearly all calibrated hours in one dot). On the diagonal = predicted risk is right."""
    fig, axes = plt.subplots(1, len(panels), figsize=(9, 4.5))
    for ax, (name, p) in zip(axes, panels.items()):
        groups = pd.DataFrame({"p": p, "y": y}).groupby(pd.qcut(p, 10, duplicates="drop"), observed=True).mean()
        top = 1.08 * groups.to_numpy().max()                 # each panel has its own zoom
        ax.plot([0, top], [0, top], "--", color="#8a8a8a", lw=1)
        ax.text(top * 0.70, top * 0.64, "perfect", color="#555555", rotation=45, ha="center", va="center")
        ax.plot(groups["p"], groups["y"], "-o", color="#2a78d6", lw=2, ms=7)
        ax.set(xlim=(0, top), ylim=(0, top), xlabel="Predicted risk", ylabel="Observed sepsis rate",
               title=f"{name} (ECE {expected_calibration_error(y, p):.3f})")
        ax.set_aspect("equal")
        ax.grid(color="#e7e7e7"); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{title}, test set (note: each panel has its own scale)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name, e.g. logistic_clean")
    ap.add_argument("--scenario", default="main", choices=["main", "cross_hospital"])
    ap.add_argument("--method", default="platt", choices=["platt", "isotonic"])
    args = ap.parse_args()

    val, test = (load_predictions(args.run, args.scenario, part) for part in ("val", "test"))
    calibrate = fit_calibrator(val["label"], val["prob"], args.method)       # validation only
    for part, df in (("val", val), ("test", test)):
        out = df.assign(prob_raw=df["prob"], prob=calibrate(df["prob"]))
        out.to_parquet(PRED_DIR / f"{args.run}_{args.scenario}_{part}_{args.method}.parquet", index=False)

    y, raw = test["label"].to_numpy(int), test["prob"].to_numpy(float)
    cal = calibrate(raw)
    before, after = quality(y, raw), quality(y, cal)
    print(f"\n== {args.run} | {args.scenario} | {args.method} | TEST ==")
    print(pd.DataFrame({"before": before, "after": after}).round(4).to_string())
    same = all(abs(before[k] - after[k]) < 1e-4 for k in ("AUROC", "AUPRC"))
    print(f"Ranking (AUROC/AUPRC) unchanged: {same}"
          + ("" if args.method == "platt" else "  (isotonic has flat steps = ties, so small changes are normal)"))

    # Platt is the default method, so only isotonic gets a suffix.
    extra = "" if args.method == "platt" else f"_{args.method}"
    path = ROOT / "results" / "figures" / f"calibration_{args.run}_{args.scenario}{extra}.png"
    plot_reliability(y, {"Before": raw, "After": cal}, f"{args.run}, {args.scenario}", path)
    print(f"Saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
