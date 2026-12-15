"""Baseline 1: Logistic Regression on flat hourly features.

Steps (same protocol every model follows):
  fit on TRAIN -> choose threshold on VAL (max Utility) -> score TEST once.
class_weight="balanced" makes a missed septic hour count ~50x more than a
false alarm, so the model does not just predict "no sepsis" everywhere.

Run from project root:  python -m src.models.logistic [--n_boot 1000] [--tag clean]
"""
import argparse
import time

import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.evaluate import choose_threshold, prediction_table, save_run
from src.flat_features import FLAT_FEATURES, load_flat

SETTINGS = {"C": 1.0, "class_weight": "balanced", "max_iter": 1000, "solver": "lbfgs"}


def predictions(model, df: pd.DataFrame) -> pd.DataFrame:
    return prediction_table(df, model.predict_proba(df[FLAT_FEATURES])[:, 1])


def run(scenario: str, n_boot: int, tag: str = "") -> dict:
    name = f"logistic_{tag}" if tag else "logistic"           # tag keeps old runs and files apart
    start = time.time()
    train, val, test = (load_flat(scenario, part) for part in ("train", "val", "test"))

    model = LogisticRegression(**SETTINGS, random_state=42)
    model.fit(train[FLAT_FEATURES], train["SepsisLabel"])
    print(f"[{scenario}] fitted in {time.time() - start:.0f}s ({model.n_iter_[0]} iterations)")

    val_pred = predictions(model, val)
    threshold, val_utility = choose_threshold(val_pred)
    print(f"[{scenario}] threshold {threshold:.2f} (val Utility {val_utility:.4f})")

    metrics = save_run(name, scenario, {**SETTINGS, "tag": tag, "features": len(FLAT_FEATURES)},
                       threshold, predictions(model, test), val_pred, n_boot)
    metrics.update(threshold=threshold, val_utility=val_utility)
    print(f"[{scenario}] done in {time.time() - start:.0f}s")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--scenarios", nargs="+", default=["main", "cross_hospital"])
    parser.add_argument("--tag", default="", help="suffix for the run name, e.g. clean")
    args = parser.parse_args()
    for s in args.scenarios:
        m = run(s, args.n_boot, args.tag)
        print(pd.Series({k: v for k, v in m.items()}).to_string(), "\n")
