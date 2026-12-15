"""Baseline 2: XGBoost (gradient-boosted trees) on the same flat hourly features.

Same protocol as logistic.py: fit on TRAIN -> threshold on VAL -> TEST once.
Trees are added one by one; after each tree we check validation AUPRC and stop
when it has not improved for 50 rounds (early stopping = no overfitting by
"too many trees"). scale_pos_weight = negatives/positives plays the role of
class_weight="balanced" in Logistic Regression.

Run from project root:  python -m src.models.xgb [--n_boot 1000] [--tag clean]
"""
import argparse
import time

import matplotlib.pyplot as plt
import pandas as pd
from xgboost import XGBClassifier

from src.evaluate import ROOT, choose_threshold, prediction_table, save_run
from src.flat_features import FLAT_FEATURES, load_flat

FIG_DIR = ROOT / "results" / "figures"
PARAMS = {"tree_method": "hist", "learning_rate": 0.05, "max_depth": 6, "subsample": 0.8,
          "colsample_bytree": 0.8, "n_estimators": 2000, "eval_metric": "aucpr",
          "early_stopping_rounds": 50}


def predictions(model, df: pd.DataFrame) -> pd.DataFrame:
    # The sklearn wrapper predicts with the best (early-stopped) number of trees.
    return prediction_table(df, model.predict_proba(df[FLAT_FEATURES])[:, 1])


def plot_importance(model, scenario: str, tag: str = "", top: int = 20) -> pd.Series:
    """Top features by gain = average loss reduction when a tree splits on that feature."""
    gain = pd.Series(model.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
    shown = gain.head(top)[::-1]                              # largest at the top of the chart
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(shown.index, shown.values, color="#257de0")
    ax.set_xlabel("Average gain per split")
    ax.set_ylabel("Feature")
    ax.set_title(f"XGBoost top {top} features by gain ({scenario})", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e7e7e7"); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"xgb_feature_importance_{scenario}{'_' + tag if tag else ''}.png", dpi=150)
    plt.close(fig)
    return gain


def run(scenario: str, n_boot: int, tag: str = "") -> dict:
    name = f"xgboost_{tag}" if tag else "xgboost"             # tag keeps old runs and files apart
    start = time.time()
    train, val, test = (load_flat(scenario, part) for part in ("train", "val", "test"))
    y = train["SepsisLabel"]
    spw = float((y == 0).sum() / (y == 1).sum())              # negatives / positives

    model = XGBClassifier(**PARAMS, scale_pos_weight=spw, n_jobs=-1, random_state=42)
    model.fit(train[FLAT_FEATURES], y,
              eval_set=[(val[FLAT_FEATURES], val["SepsisLabel"])], verbose=False)
    trees = model.best_iteration + 1
    print(f"[{scenario}] {trees} trees (best val AUPRC {model.best_score:.4f}), "
          f"scale_pos_weight {spw:.1f}, fitted in {time.time() - start:.0f}s")

    val_pred = predictions(model, val)
    threshold, val_utility = choose_threshold(val_pred)
    print(f"[{scenario}] threshold {threshold:.2f} (val Utility {val_utility:.4f})")

    gain = plot_importance(model, scenario, tag)
    print(f"[{scenario}] top 10 features by gain:\n{gain.head(10).round(1).to_string()}")

    settings = {**PARAMS, "tag": tag, "scale_pos_weight": round(spw, 2), "best_trees": trees,
                "features": len(FLAT_FEATURES)}
    metrics = save_run(name, scenario, settings, threshold, predictions(model, test), val_pred, n_boot)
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
        print(pd.Series(m).to_string(), "\n")
