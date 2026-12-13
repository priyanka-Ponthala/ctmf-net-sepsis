"""Load all PhysioNet 2019 patient files into one table.

Each patient is one .psv file (pipe-separated, one row per ICU hour).
We stack them into a single DataFrame with three extra columns:
    patient_id  - file name without extension, e.g. "p000001"
    hospital    - "A" (training_setA) or "B" (training_setB)
    hour        - 0, 1, 2, ... row position within the patient's stay
and save it once to data/processed/all_patients.parquet,
so later steps never have to re-read 40k small files.

Run from the project root:  python src/load_data.py
"""
from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW_DIRS = {"A": ROOT / "data/raw/training_setA", "B": ROOT / "data/raw/training_setB"}
OUT_FILE = ROOT / "data/processed/all_patients.parquet"


def load_patient(path: Path, hospital: str) -> pd.DataFrame:
    """Read one patient file and add the id, hospital and hour columns."""
    df = pd.read_csv(path, sep="|")
    df.insert(0, "patient_id", path.stem)
    df.insert(1, "hospital", hospital)
    df.insert(2, "hour", range(len(df)))  # hour index within this stay
    return df


def load_all() -> pd.DataFrame:
    """Read every patient from both hospitals into one DataFrame."""
    frames = []
    for hospital, folder in RAW_DIRS.items():
        files = sorted(folder.glob("*.psv"))
        for path in tqdm(files, desc=f"Hospital {hospital}"):
            frames.append(load_patient(path, hospital))
    # One concat at the end is much faster than appending inside the loop.
    return pd.concat(frames, ignore_index=True)


def summarise(df: pd.DataFrame) -> None:
    """Print the basic counts we need to sanity-check the data."""
    print(f"\nTotal rows (patient-hours): {len(df):,}")
    # A patient is septic if SepsisLabel is 1 in any of their hours.
    per_patient = df.groupby(["hospital", "patient_id"])["SepsisLabel"].max()
    summary = per_patient.groupby("hospital").agg(patients="count", septic="sum")
    print(summary.to_string())
    print(f"Septic patients overall: {int(per_patient.sum()):,} "
          f"of {len(per_patient):,} ({100 * per_patient.mean():.2f}%)")
    print(f"Septic patient-hours: {100 * df['SepsisLabel'].mean():.2f}%")


if __name__ == "__main__":
    data = load_all()
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(OUT_FILE, index=False)
    print(f"Saved {OUT_FILE.relative_to(ROOT)}  shape={data.shape}")
    summarise(data)
