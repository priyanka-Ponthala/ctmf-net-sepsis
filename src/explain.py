"""Explain CTMF-Net: which branch does it trust (gate), which inputs matter (SHAP)?

  Gate  g near 1 = the model leans on the Clinical Trajectory branch (the numbers),
        g near 0 = on the Measurement Pattern branch (what was measured, and when).
  SHAP  shares out one patient's risk (minus the average risk of a few training patients)
        over the inputs: positive = pushed the risk up, negative = pushed it down.

Run from project root:
    python -m src.explain --run ctmf_net_lr5e-4_ema_clean --scenario main
Saves figures to results/figures/ and tables to results/ (or everything to --out).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")                 # be gentle: this may run next to training

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from matplotlib.patches import Patch

from src.alerts import add_timing
from src.dataset import GROUPS, PatientDataset
from src.evaluate import ROOT
from src.models.ctmf_net import CLINICAL_KEYS
from src.preprocess import STATIC, _read_json
from src.train import CKPT_DIR, build_model, eval_loader

PATTERN_KEYS = ["masks", "gaps"]
KEYS = CLINICAL_KEYS + PATTERN_KEYS                           # order of the 181 inputs below
FEATURES = [f for k in KEYS for f in GROUPS[k]]
SUBGROUP = [k for k in KEYS for _ in GROUPS[k]]
SIZES = [len(GROUPS[k]) for k in KEYS]
BLUE, ORANGE = "#257de0", "#f47230"                           # clinical values, measurement pattern


def load_model(run: str, scenario: str):
    """Rebuild the model from the settings stored in its checkpoint (CPU, dropout off)."""
    ckpt = torch.load(CKPT_DIR / f"{run}_{scenario}.pt", map_location="cpu")
    args = argparse.Namespace(**ckpt["args"])
    assert args.branch == "both" and args.fusion == "gate", "only the gated two-branch model has a gate"
    model = build_model(args)
    model.load_state_dict(ckpt["model"])
    return model.eval()


# -------------------------------------------------------------------- gate
@torch.no_grad()
def gate_per_hour(model, ds, scenario: str) -> pd.DataFrame:
    """One row per real hour with g = mean of the 64 gate values."""
    stats, k = _read_json(f"stats_{scenario}.json"), STATIC.index("ICULOS")
    rows = []
    for batch in eval_loader(ds, 64):
        _, gate = model(batch, return_gate=True)
        valid = batch["pad_mask"].bool()
        iculos = batch["static"][..., k] * stats["std"]["ICULOS"] + stats["mean"]["ICULOS"]   # undo z-score
        rows.append(pd.DataFrame({
            "patient_id": np.repeat(batch["patient_id"], valid.sum(1).numpy()),
            "hour": batch["hour"][valid].numpy(), "label": batch["labels"][valid].numpy().astype(int),
            "icu_hour": iculos[valid].numpy().round(), "g": gate.mean(-1)[valid].numpy()}))
    return add_timing(pd.concat(rows, ignore_index=True))     # adds 'useful' = in [t_sepsis-12, t_sepsis+3]


def gate_table(df: pd.DataFrame) -> pd.DataFrame:
    septic, t = df["lead"].notna(), df["icu_hour"]
    groups = {
        "Septic patients": septic, "Non-septic patients": ~septic,
        "Inside useful window": df["useful"], "Outside (all patients)": ~df["useful"],
        "Outside (septic patients only)": septic & ~df["useful"],   # fairer: same patients, other hours
        "ICU hours 0-6": t <= 6, "ICU hours 6-24": (t > 6) & (t <= 24),
        "ICU hours 24-48": (t > 24) & (t <= 48), "ICU hours 48+": t > 48}
    rows = [{"group": name, "hours": int(m.sum()), "patients": df.loc[m, "patient_id"].nunique(),
             "mean_g": df.loc[m, "g"].mean(), "q25": df.loc[m, "g"].quantile(0.25),
             "q75": df.loc[m, "g"].quantile(0.75)} for name, m in groups.items()]
    return pd.DataFrame(rows)


def plot_gate(table: pd.DataFrame, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    y = np.array([0, 1, 2.6, 3.6, 4.6, 6.2, 7.2, 8.2, 9.2])   # gaps separate the three questions
    ax.hlines(y, table["q25"], table["q75"], color=BLUE, lw=2, alpha=0.5)
    ax.plot(table["mean_g"], y, "o", color=BLUE, ms=8)
    for yi, g in zip(y, table["mean_g"]):
        ax.annotate(f"{g:.3f}", (g, yi), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    ax.axvline(0.5, color="#8a8a8a", ls="--", lw=1)
    ax.set_yticks(y, table["group"]); ax.invert_yaxis()
    ax.set_xlabel("Mean gate g   (lower = measurement pattern, higher = clinical values)\n"
                  "dot = mean, line = middle 50% of hours, dashed = equal trust")
    ax.set_title(title, fontweight="bold")
    _clean(ax); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# -------------------------------------------------------------------- SHAP
class LastHourRisk(torch.nn.Module):
    """One tensor (B, T, 181) in -> sigmoid risk at the last hour out, as shap expects."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        batch = dict(zip(KEYS, torch.split(x, SIZES, dim=-1)))
        return torch.sigmoid(self.model(batch)[:, -1:])


def sequence(ds, i: int) -> torch.Tensor:
    item = ds[i]
    return torch.cat([item[k] for k in KEYS], dim=-1)         # (T, 181)


def shap_last_hour(model, train_ds, test_ds, n_test: int, n_background: int, nsamples: int = 200, seed: int = 42):
    """SHAP per patient and feature, summed over the patient's hours.
    GradientExplainer walks from background patients to this patient, so both need the same
    length: the background = training patients cut to this patient's T hours (no padding)."""
    rng, risk = np.random.default_rng(seed), LastHourRisk(model)
    longest = np.sort(train_ds.lengths)[-n_background]        # enough background patients up to this length
    usable = test_ds.lengths <= longest
    # Half septic, half not: a random sample would contain only ~7% septic patients.
    picks = [rng.permutation(np.flatnonzero(usable & (test_ds.septic == s)))[:n_test // 2] for s in (True, False)]
    rows, checks = [], []
    for n, i in enumerate(np.concatenate(picks)):
        x, T = sequence(test_ds, i)[None], int(test_ds.lengths[i])
        pool = rng.choice(np.flatnonzero(train_ds.lengths >= T), n_background, replace=False)
        background = torch.stack([sequence(train_ds, j)[:T] for j in pool])
        sv = shap.GradientExplainer(risk, background, batch_size=50).shap_values(x, nsamples=nsamples, rseed=seed)
        rows.append(np.asarray(sv).reshape(T, len(FEATURES)).sum(0))
        with torch.no_grad():                                 # SHAP must add up to risk - average background risk
            checks.append((rows[-1].sum(), float(risk(x) - risk(background).mean())))
        if (n + 1) % 25 == 0:
            print(f"  SHAP: {n + 1} patients done", flush=True)
    septic = np.repeat([True, False], [len(p) for p in picks])
    return np.array(rows), septic, np.array(checks)


def shap_table(values: np.ndarray, septic: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({
        "feature": FEATURES, "subgroup": SUBGROUP,
        "group": np.where(np.isin(SUBGROUP, PATTERN_KEYS), "measurement pattern", "clinical values"),
        "importance": np.abs(values).mean(0),                 # average size of the push, up or down
        "mean_shap_septic": values[septic].mean(0),           # direction of the push
        "mean_shap_nonseptic": values[~septic].mean(0)}).sort_values("importance", ascending=False)


def plot_bars(names, sizes, is_pattern, title: str, xlabel: str, path: Path) -> None:
    """Horizontal bars, largest on top, coloured by the two groups."""
    fig, ax = plt.subplots(figsize=(8, 1.8 + 0.27 * len(names)))
    ax.barh(names, sizes, height=0.7, color=np.where(is_pattern, ORANGE, BLUE))
    ax.invert_yaxis()
    ax.set_xlabel(xlabel); ax.set_title(title, fontweight="bold")
    ax.legend(handles=[Patch(color=BLUE, label="clinical values"), Patch(color=ORANGE, label="measurement pattern")],
              loc="lower right", frameon=False)
    _clean(ax); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _clean(ax) -> None:
    ax.grid(axis="x", color="#e7e7e7"); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


# -------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="e.g. ctmf_net_lr5e-4_ema_clean")
    ap.add_argument("--scenario", default="main", choices=["main", "cross_hospital"])
    ap.add_argument("--part", default="test", choices=["val", "test"])
    ap.add_argument("--n_shap", type=int, default=300, help="patients explained (half septic)")
    ap.add_argument("--n_background", type=int, default=50)
    ap.add_argument("--max_patients", type=int, default=None, help="use fewer patients (smoke test)")
    ap.add_argument("--out", type=Path, default=None, help="save everything here, e.g. for a smoke test")
    args = ap.parse_args()
    torch.set_num_threads(4)
    figures, tables = (args.out, args.out) if args.out else (ROOT / "results" / "figures", ROOT / "results")
    figures.mkdir(parents=True, exist_ok=True)
    name, title = f"{args.run}_{args.scenario}", f"{args.run} ({args.scenario}, {args.part})"

    model = load_model(args.run, args.scenario)
    ds = PatientDataset(args.scenario, args.part, args.max_patients)

    table = gate_table(gate_per_hour(model, ds, args.scenario))
    table.round(4).to_csv(tables / f"gate_{name}.csv", index=False)
    plot_gate(table, f"Which branch is trusted?\n{title}", figures / f"gate_{name}.png")
    print(f"\n== Gate | {title} ==\n{table.round(3).to_string(index=False)}", flush=True)

    train_ds = PatientDataset(args.scenario, "train", args.max_patients or 5000)   # background pool
    values, septic, checks = shap_last_hour(model, train_ds, ds, args.n_shap, args.n_background)
    table = shap_table(values, septic)
    table.round(6).to_csv(tables / f"shap_{name}.csv", index=False)
    n = f"{len(values)} patients, {septic.sum()} septic"
    top = table.head(20)
    plot_bars(top["feature"], top["importance"], top["group"] == "measurement pattern",
              f"Top 20 inputs, {n}\n{title}", "Mean |SHAP| on the risk at the last hour", figures / f"shap_top20_{name}.png")
    share = table.groupby(["group", "subgroup"])["importance"].sum().sort_values(ascending=False) / table["importance"].sum()
    group = share.index.get_level_values("group")
    plot_bars(share.index.get_level_values("subgroup"), 100 * share.to_numpy(), group == "measurement pattern",
              f"Importance by input type, {n}\n{title}", "Share of total mean |SHAP| (%)", figures / f"shap_groups_{name}.png")
    print(f"\n== SHAP | {title} | {n} ==\n{top.round(4).to_string(index=False)}")
    print(f"\nShare per input type (%):\n{(100 * share).round(1).to_string()}")
    print(f"\nShare per group (%):\n{(100 * share.groupby('group').sum()).round(1).to_string()}")
    print(f"\nAdd-up check: |sum of SHAP - (risk - background risk)| mean {np.abs(checks[:, 0] - checks[:, 1]).mean():.4f}, "
          f"typical |risk - background risk| {np.abs(checks[:, 1]).mean():.4f}, correlation {np.corrcoef(checks.T)[0, 1]:.3f}")


if __name__ == "__main__":
    main()
