"""Flat (one row = one patient-hour) features for Logistic Regression and XGBoost.

= the 157 features from load_split()
+ for the 8 vitals, causal 3-hour rolling statistics within each patient:
    mean3h  mean of hours t-2..t        (smooths noise)
    std3h   std  of hours t-2..t        (instability)
    diff3h  value(t) - value(t-2)       (short-term trend)
Rolling windows end at hour t, so nothing from the future is used.
Hours with fewer than 3 past rows use what exists (std/diff -> 0).
"""
import pandas as pd

from src.preprocess import FEATURES, META, VITALS, load_split

WINDOW = 3
ROLL_FEATURES = ([f"{v}_mean3h" for v in VITALS] + [f"{v}_std3h" for v in VITALS]
                 + [f"{v}_diff3h" for v in VITALS])
FLAT_FEATURES = FEATURES + ROLL_FEATURES


def add_rolling(df: pd.DataFrame) -> pd.DataFrame:
    """Add rolling features to a load_split() table (sorted by patient, hour)."""
    g = df.groupby("patient_id", sort=False)[VITALS]
    roll = g.rolling(WINDOW, min_periods=1)
    # groupby-rolling returns a (patient_id, row) index; drop the patient level to realign.
    mean = roll.mean().droplevel(0).sort_index()
    std = roll.std().droplevel(0).sort_index().fillna(0)
    diff = (df[VITALS] - g.shift(WINDOW - 1)).fillna(0)
    extra = pd.concat([mean.add_suffix("_mean3h"), std.add_suffix("_std3h"),
                       diff.add_suffix("_diff3h")], axis=1).astype("float32")
    return pd.concat([df, extra], axis=1)


def load_flat(scenario: str, part: str) -> pd.DataFrame:
    """META columns + FLAT_FEATURES for one split part."""
    return add_rolling(load_split(scenario, part))[META + FLAT_FEATURES]
