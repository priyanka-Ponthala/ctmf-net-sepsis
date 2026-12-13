"""PyTorch data for sequence models: ONE item = ONE patient's whole ICU stay.

Built from load_split() (filled + z-scored, training statistics only), so the
sequence models see exactly the same features as LR / XGBoost.
Each item is a dict of tensors with one row per hour:
    values  (T, 34)  z-scored, forward-filled (= last observed value when not measured now)
    masks   (T, 34)  1 = measured this hour
    gaps    (T, 34)  hours since last measured (log1p and z-score undone; GRU-D needs real hours)
    deltas  (T, 34)  change at a new measurement (z-scored)
    context (T, 15)  running max/min + lab count
    static  (T, 6)   Age, Gender, Unit1, Unit2, HospAdmTime, ICULOS
    rolling (T, 24)  3-hour mean/std/diff of the 8 vitals (same function as flat_features.py)
    labels  (T,)     SepsisLabel per hour
"""
import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, WeightedRandomSampler

from src.flat_features import ROLL_FEATURES, add_rolling
from src.preprocess import CONTEXT, DELTAS, GAPS, MASKS, SIGNALS, STATIC, _read_json, load_split

GROUPS = {"values": SIGNALS, "masks": MASKS, "gaps": GAPS, "deltas": DELTAS,
          "context": CONTEXT, "static": STATIC, "rolling": ROLL_FEATURES}


class PatientDataset(Dataset):
    def __init__(self, scenario: str, part: str, max_patients: int = None, seed: int = 42):
        df = load_split(scenario, part)                   # sorted by patient, hour
        if max_patients:                                  # --quick: small random subset
            ids = df["patient_id"].drop_duplicates().sample(max_patients, random_state=seed)
            df = df[df["patient_id"].isin(ids)].reset_index(drop=True)
        df = add_rolling(df)                              # causal, per patient: same as LR / XGBoost

        # Undo z-score and log1p on gaps -> hours since last measurement.
        stats = _read_json(f"stats_{scenario}.json")
        mean, std = pd.Series(stats["mean"])[GAPS], pd.Series(stats["std"])[GAPS]
        gap_hours = np.expm1(df[GAPS] * std + mean).clip(lower=0)

        self.arrays = {k: df[cols].to_numpy(np.float32) for k, cols in GROUPS.items()}
        self.arrays["gaps"] = gap_hours.to_numpy(np.float32)
        self.arrays["labels"] = df["SepsisLabel"].to_numpy(np.float32)
        self.hours = df["hour"].to_numpy(np.int64)

        # One (start, end) row range per patient.
        pid = df["patient_id"].to_numpy()
        starts = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1]])
        self.slices = list(zip(starts, np.r_[starts[1:], len(df)]))
        self.patient_ids = pid[starts]
        self.lengths = np.diff(np.r_[starts, len(df)])
        self.septic = np.array([self.arrays["labels"][s:e].max() for s, e in self.slices]) > 0

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, i):
        s, e = self.slices[i]
        # torch.tensor copies the slice: safe even if pandas gave read-only memory.
        item = {k: torch.tensor(a[s:e]) for k, a in self.arrays.items()}
        item["hour"] = torch.tensor(self.hours[s:e])
        item["patient_id"] = self.patient_ids[i]
        return item


def collate(items: list) -> dict:
    """Pad every patient to the longest stay in the batch (padding at the END,
    so causal models never see it before real hours). pad_mask = 1 on real hours."""
    batch = {k: pad_sequence([it[k] for it in items], batch_first=True)
             for k in items[0] if k != "patient_id"}
    lengths = torch.tensor([len(it["labels"]) for it in items])
    batch["pad_mask"] = (torch.arange(lengths.max())[None, :] < lengths[:, None]).float()
    batch["patient_id"] = [it["patient_id"] for it in items]
    return batch


def patient_sampler(ds: PatientDataset, n_per_epoch: int = 8000, septic_share: float = 0.25,
                    seed: int = 42) -> WeightedRandomSampler:
    """Draw n_per_epoch patients (with replacement); septic patients make up
    ~septic_share of each epoch instead of ~7%. Fixed epoch size = predictable time."""
    weights = np.where(ds.septic, septic_share / ds.septic.sum(),
                       (1 - septic_share) / (~ds.septic).sum())
    gen = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), n_per_epoch,
                                 replacement=True, generator=gen)
