"""Preprocessing: patient splits, causal features, training-only statistics.

Pipeline (run once:  python src/preprocess.py)
  0. clean_values()       impossible values -> NaN       -> results/cleaning_report.csv
  1. engineer_features()  per-patient, causal features  -> features.parquet
  2. make_splits()        patient-level splits           -> splits.json
  3. fit_stats()          medians / means / stds fitted on TRAINING
                          patients of each scenario      -> stats_<scenario>.json
Every model then calls load_split(scenario, part) to get filled, z-scored data.

Why the split happens AFTER feature engineering: every feature only looks at
the same patient's past hours, so it does not depend on which split the
patient is in. Anything that uses other patients (medians, means, stds) is
fitted later on training patients only.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
SEED = 42
MAX_GAP = 72  # hours; longer gaps carry no extra information
Z_CLIP = 20   # cap on |z|: real but extreme values (WBC 400 in leukaemia) stay "very high" without dominating

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LABS = ["BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
        "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
        "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
        "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
        "Fibrinogen", "Platelets"]
SIGNALS = VITALS + LABS                                   # 34 time-varying signals

# Plausible range (low, high) per signal, in the dataset's units. Deliberately WIDE:
# very sick patients have extreme but real values, so we only remove what a living
# patient cannot have (typing / unit / sensor errors, e.g. FiO2 = 4000 or -50).
# Fixed medical knowledge, not fitted on data -> no leakage between splits.
RANGES = {
    "HR": (20, 300), "O2Sat": (50, 100), "Temp": (25, 45), "SBP": (40, 300),
    "MAP": (20, 250), "DBP": (10, 200), "Resp": (2, 80), "EtCO2": (5, 100),
    "BaseExcess": (-40, 40), "HCO3": (2, 60), "FiO2": (0.21, 1.0), "pH": (6.5, 8.0),
    "PaCO2": (10, 150), "SaO2": (20, 100), "AST": (1, 20000), "BUN": (1, 250),
    "Alkalinephos": (5, 3000), "Calcium": (0.5, 20),      # ~1 = ionised (mmol/L), ~8 = total (mg/dL)
    "Chloride": (60, 150), "Creatinine": (0.1, 25), "Bilirubin_direct": (0, 50),
    "Glucose": (10, 1000), "Lactate": (0.1, 30), "Magnesium": (0.5, 10),
    "Phosphate": (0.2, 20), "Potassium": (1.5, 12), "Bilirubin_total": (0, 60),
    "TroponinI": (0, 500), "Hct": (5, 70), "Hgb": (2, 25), "PTT": (10, 250),
    "WBC": (0, 500), "Fibrinogen": (20, 2000), "Platelets": (1, 2000),
}
KEY_VARS = ["HR", "Resp", "Temp", "MAP", "Lactate", "WBC", "Creatinine"]
STATIC = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
BINARY = ["Gender", "Unit1", "Unit2"]                     # 0/1: filled, not z-scored
META = ["patient_id", "hospital", "hour", "SepsisLabel"]

MASKS = [f"{s}_mask" for s in SIGNALS]
GAPS = [f"{s}_gap" for s in SIGNALS]
DELTAS = [f"{s}_delta" for s in SIGNALS]
CONTEXT = [f"{v}_max" for v in KEY_VARS] + [f"{v}_min" for v in KEY_VARS] + ["lab_count"]
FEATURE_GROUPS = {"values": SIGNALS, "masks": MASKS, "gaps": GAPS,
                  "deltas": DELTAS, "context": CONTEXT, "static": STATIC}
FEATURES = [c for cols in FEATURE_GROUPS.values() for c in cols]
FILL_COLS = SIGNALS + CONTEXT + STATIC                    # the only columns that can be NaN
ZSCORE_COLS = [c for c in FEATURES if c not in MASKS and c not in BINARY]


# ---------------------------------------------------------------- 0. cleaning
def clean_values(raw: pd.DataFrame) -> tuple:
    """Values outside RANGES become NaN = "not measured", so the mask, gap and
    forward-fill ignore them too. Returns (cleaned table, report per variable)."""
    raw, rows = raw.copy(), []
    for v in SIGNALS:
        low, high = RANGES[v]
        below, above = raw[v] < low, raw[v] > high        # NaN compares False -> stays NaN
        measured = int(raw[v].notna().sum())
        removed = int(below.sum() + above.sum())
        rows.append({"variable": v, "low": low, "high": high, "measured": measured,
                     "below": int(below.sum()), "above": int(above.sum()), "removed": removed,
                     "removed_pct": round(100 * removed / measured, 4)})
        raw.loc[below | above, v] = np.nan
    return raw, pd.DataFrame(rows)


# ---------------------------------------------------------------- 1. features
def engineer_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Build all features. Every operation is grouped by patient and only
    moves forward in time (ffill, shift(1), cummax, cumsum), so hour t never
    sees hours after t."""
    raw = raw.sort_values(["patient_id", "hour"]).reset_index(drop=True)
    pid = raw["patient_id"]
    values = raw[SIGNALS]
    mask = values.notna()

    # Time gap: ICULOS = hours since ICU admission (some records start after hour 1).
    t = raw["ICULOS"].to_numpy(float)[:, None]
    last_t = pd.DataFrame(np.where(mask, t, np.nan)).groupby(pid).ffill().to_numpy()
    gap = np.where(np.isnan(last_t), t, t - last_t)       # never measured -> hours since admission
    gap = np.log1p(np.clip(gap, 0, MAX_GAP))

    filled = values.groupby(pid).ffill()                  # last known value (NaN if none yet)
    prev = filled.groupby(pid).shift(1)                   # last known value BEFORE this hour
    delta = (values - prev).where(mask, 0).fillna(0)      # change only when newly measured

    key = filled[KEY_VARS].groupby(pid)
    lab_count = mask[LABS].sum(axis=1).groupby(pid).cumsum()

    out = pd.concat([
        raw[META], filled,
        pd.DataFrame(mask.to_numpy(np.uint8), columns=MASKS),
        pd.DataFrame(gap, columns=GAPS),
        delta.set_axis(DELTAS, axis=1),
        key.cummax().add_suffix("_max"), key.cummin().add_suffix("_min"),
        lab_count.rename("lab_count"), raw[STATIC],
    ], axis=1)
    floats = [c for c in FEATURES if c not in MASKS]
    out[floats] = out[floats].astype(np.float32)
    return out


# ------------------------------------------------------------------ 2. splits
def make_splits(raw: pd.DataFrame) -> dict:
    """Patient-level splits. Stratifying keeps the septic rate (and the
    hospital mix) the same in every part."""
    pat = raw.groupby("patient_id").agg(hospital=("hospital", "first"),
                                        septic=("SepsisLabel", "max"))
    ids = pat.index.to_numpy(dtype=str)                   # plain numpy, as sklearn expects
    strata = (pat["septic"].astype(str) + pat["hospital"]).to_numpy(dtype=str)
    train, rest, _, rest_strata = train_test_split(ids, strata, test_size=0.30,
                                                   stratify=strata, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest_strata, random_state=SEED)

    is_a = pat["hospital"].to_numpy() == "A"
    a_train, a_val = train_test_split(ids[is_a], test_size=0.15,
                                      stratify=pat["septic"].to_numpy()[is_a], random_state=SEED)
    b_test = ids[~is_a]

    as_list = lambda ids: sorted(map(str, ids))
    return {"main": {"train": as_list(train), "val": as_list(val), "test": as_list(test)},
            "cross_hospital": {"train": as_list(a_train), "val": as_list(a_val), "test": as_list(b_test)}}


# ------------------------------------------------------------------- 3. stats
def fit_stats(feats: pd.DataFrame, train_ids: list) -> dict:
    """Median (for filling) and mean/std (for z-scores) from training patients.
    Mean/std use observed values only, so rare labs are not squashed by the fill."""
    tr = feats[feats["patient_id"].isin(train_ids)]
    median = tr[FILL_COLS].median()
    z = tr[ZSCORE_COLS].copy()
    # A delta is 0 in every hour without a new measurement. Counting those zeros gives a
    # tiny std and turns any real lab change into a z-score of 100+, so skip them.
    z[DELTAS] = z[DELTAS].where(tr[MASKS].to_numpy(bool))
    mean, std = z.mean(), z.std()
    empty = median.index[median.isna()].tolist()          # no training values at all
    constant = std.index[(std < 1e-8) & std.notna()].tolist()
    return {"median": median.fillna(0).astype(float).to_dict(),
            "mean": mean.fillna(0).astype(float).to_dict(),
            "std": std.where(std >= 1e-8, 1.0).fillna(1.0).astype(float).to_dict(),
            "empty": empty, "constant": constant}


# ------------------------------------------------------------- 4. load_split
@lru_cache(maxsize=1)
def _features() -> pd.DataFrame:
    return pd.read_parquet(PROC / "features.parquet")


def _read_json(name: str) -> dict:
    return json.loads((PROC / name).read_text())


def unseen_signals(stats: dict) -> list:
    """Signals with NO training values in this scenario (e.g. EtCO2 in Hospital A)."""
    return [v for v in stats["empty"] if v in SIGNALS]


def load_split(scenario: str, part: str) -> pd.DataFrame:
    """Rows of one split part, NaNs filled with the training median and
    continuous features z-scored with training mean/std. Masks stay 0/1.
    scenario: "main" | "cross_hospital";  part: "train" | "val" | "test"."""
    ids = _read_json("splits.json")[scenario][part]
    stats = _read_json(f"stats_{scenario}.json")
    df = _features()
    df = df[df["patient_id"].isin(ids)].reset_index(drop=True)
    X = df[FEATURES].astype(np.float32)

    # A signal never seen in training has no real mean/std (fallback 0/1), so its
    # raw values (EtCO2 ~35) would become huge z-scores hitting untrained weights.
    # Rule: treat it as NEVER measured in every part, exactly as training saw it.
    unseen = unseen_signals(stats)
    for v in unseen:
        X[f"{v}_mask"] = 0
        X[f"{v}_gap"] = np.log1p(np.clip(df["ICULOS"], 0, MAX_GAP))   # = "never measured" gap

    X = X.fillna(pd.Series(stats["median"]))
    mean, std = pd.Series(stats["mean"]), pd.Series(stats["std"])
    X[ZSCORE_COLS] = ((X[ZSCORE_COLS] - mean[ZSCORE_COLS]) / std[ZSCORE_COLS]).astype(np.float32)
    X[ZSCORE_COLS] = X[ZSCORE_COLS].clip(-Z_CLIP, Z_CLIP)

    for v in unseen:                      # after z-scoring: value, change, context = 0
        cols = [v, f"{v}_delta"] + [c for c in (f"{v}_max", f"{v}_min") if c in X]
        X[cols] = 0.0                     # rolling features built from 0 are also 0
    return pd.concat([df[META], X], axis=1)


# ------------------------------------------------------------------ 5. checks
def check_no_overlap(splits: dict) -> None:
    for scenario, parts in splits.items():
        sets = {p: set(ids) for p, ids in parts.items()}
        shared = (sets["train"] & sets["val"]) | (sets["train"] & sets["test"]) | (sets["val"] & sets["test"])
        print(f"  {scenario:15s} overlap between parts: {len(shared)} patients "
              f"({'OK' if not shared else 'FAIL'})")
        assert not shared


def check_leakage(raw: pd.DataFrame, n: int = 5) -> None:
    """Features for hours 0..k-1 must be identical whether or not later hours exist."""
    rng = np.random.default_rng(SEED)
    for pid in rng.choice(raw["patient_id"].unique(), n, replace=False):
        p = raw[raw["patient_id"] == pid]
        k = int(rng.integers(1, len(p)))                  # cut strictly before the end
        full = engineer_features(p).iloc[:k][FEATURES].to_numpy(float)
        cut = engineer_features(p.iloc[:k])[FEATURES].to_numpy(float)
        same = np.allclose(full, cut, equal_nan=True)
        print(f"  {pid}: stay {len(p):3d} h, cut at k={k:3d} -> identical: {same}")
        assert same


def main() -> None:
    raw, report = clean_values(pd.read_parquet(PROC / "all_patients.parquet"))
    report.to_csv(ROOT / "results" / "cleaning_report.csv", index=False)
    print("== Cleaning: values outside the plausible range -> NaN ==")
    print(report.to_string(index=False))
    print(f"Total removed: {report['removed'].sum():,} of {report['measured'].sum():,} measurements\n")

    feats = engineer_features(raw)
    feats.to_parquet(PROC / "features.parquet", index=False)
    print(f"Saved features.parquet  shape={feats.shape}")

    splits = make_splits(raw)
    (PROC / "splits.json").write_text(json.dumps(splits))
    for scenario in splits:
        stats = fit_stats(feats, splits[scenario]["train"])
        (PROC / f"stats_{scenario}.json").write_text(json.dumps(stats, indent=1))
        print(f"[{scenario}] signals with no training values -> treated as never measured: "
              f"{unseen_signals(stats) or 'none'}")
        if stats["constant"]:
            print(f"WARNING [{scenario}] constant in training -> std set to 1: {stats['constant']}")

    print(f"\n== Features: {len(FEATURES)} ==")
    for group, cols in FEATURE_GROUPS.items():
        print(f"  {group:7s} ({len(cols):2d}): {', '.join(cols)}")

    print("\n== Split overlap ==")
    check_no_overlap(splits)

    print("\n== Parts after load_split (fill + z-score) ==")
    for scenario, parts in splits.items():
        for part in parts:
            d = load_split(scenario, part)
            finite = np.isfinite(d[FEATURES].to_numpy()).all()
            septic = d.groupby("patient_id")["SepsisLabel"].max()
            hosp = d.groupby("patient_id")["hospital"].first().value_counts().to_dict()
            print(f"  {scenario:15s} {part:5s}: {len(septic):6,} patients {hosp}, "
                  f"{int(septic.sum()):5,} septic ({100 * septic.mean():.2f}%), "
                  f"{len(d):9,} rows, all finite: {finite}")
            z = d[ZSCORE_COLS].abs()
            at_cap = (z >= Z_CLIP).sum()
            top = at_cap[at_cap > 0].sort_values(ascending=False).head(4).to_dict()
            print(f"      max |z| {z.max().max():.1f}; capped at {Z_CLIP}: {at_cap.sum():,} of {z.size:,} values, most in {top}")
            assert finite and z.max().max() <= Z_CLIP

    print("\n== Leakage test (features at hour t use only hours <= t) ==")
    check_leakage(raw)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
