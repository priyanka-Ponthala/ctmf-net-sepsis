"""Final results (Phase 6 wrap-up): tables, ablation with seed ranges, and figures.

Reads results/runs.csv only (every test metric is already there): no training, no inference.
    python -m src.final_report
Writes results/final/{main_results,ablation}.{csv,md}, results/final/summary.md and three figures
in results/figures/. Re-running gives the same files.

Why seeds matter: CTMF-Net and GRU-D were trained with 3 seeds (42, 1, 2). The spread between
seeds is the "noise floor": an ablation that moves a metric by less than that spread cannot be
told apart from simply retraining with another seed.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # write files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT, FIG = ROOT / "results" / "final", ROOT / "results" / "figures"
TAG = "lr5e-4_ema_clean"
SEEDS = {"42": "", "1": "_s1", "2": "_s2"}           # seed -> run-name suffix (seed 42 has none)
SCENARIOS = {"main": "Main test", "cross_hospital": "Cross-hospital (A → B)"}
METRICS = ["auroc", "auprc", "f1", "utility"]
# display name -> run name (seeded models are listed with their seed-42 name)
MODELS = {"Logistic Regression": "logistic_clean", "XGBoost": "xgboost_clean",
          "GRU-D": f"gru_d_{TAG}", "CTMF-Net": f"ctmf_net_{TAG}", "CTMF-Net + XGBoost": "ens_ctmf_xgb_clean"}
SEEDED = {"GRU-D", "CTMF-Net"}
ABLATIONS = {"Clinical branch only": f"ctmf_net_clinical_{TAG}", "Missingness branch only": f"ctmf_net_missing_{TAG}",
             "Concat fusion (no gate)": f"ctmf_net_concat_{TAG}", "No mask input": f"ctmf_net_nomask_{TAG}",
             "No time-gap input": f"ctmf_net_nogap_{TAG}"}
COLORS = {"CTMF-Net": "#0E7490", "CTMF-Net + XGBoost": "#22A6C5", "GRU-D": "#7C3AED"}   # others grey

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})


def load() -> pd.DataFrame:
    runs = pd.read_csv(ROOT / "results" / "runs.csv")
    return runs.drop_duplicates(["model", "scenario"], keep="last")   # a re-run replaces the older row


def row(runs, model, scen):
    r = runs[(runs.model == model) & (runs.scenario == scen)]
    return None if r.empty else r.iloc[0]


def seeds(runs, model, scen) -> pd.DataFrame:
    """One row per seed of a seeded model (seed 42, 1, 2)."""
    rows = {s: row(runs, model + suf, scen) for s, suf in SEEDS.items()}
    missing = [s for s, r in rows.items() if r is None]
    if missing:
        raise SystemExit(f"{model} {scen}: seed run(s) {missing} not in runs.csv")
    return pd.DataFrame(rows).T


# ------------------------------------------------------------------ 1. main results
def main_results(runs) -> pd.DataFrame:
    out = []
    for scen in SCENARIOS:
        for name, model in MODELS.items():
            if name in SEEDED:
                s = seeds(runs, model, scen)[METRICS].astype(float)
                rec = {f"{m}_mean": s[m].mean() for m in METRICS} | {f"{m}_sd": s[m].std(ddof=1) for m in METRICS}
                rec["runs"] = "mean ± SD, seeds 42/1/2"
            else:
                r = row(runs, model, scen)
                rec = {f"{m}_mean": r[m] for m in METRICS} | {f"{m}_sd": np.nan for m in METRICS}
                rec["runs"] = "single run (seed 42)"
            out.append({"scenario": scen, "model": name} | rec)
    return pd.DataFrame(out)


def fmt(mean, sd) -> str:
    return f"{mean:.3f}" if np.isnan(sd) else f"{mean:.3f} ± {sd:.3f}"


def main_md(t) -> str:
    lines = ["# Main results (test set)", "",
             "CTMF-Net and GRU-D: mean ± SD over 3 seeds (42, 1, 2). Logistic Regression, XGBoost and the "
             "CTMF-Net + XGBoost ensemble: single run (the ensemble uses the seed-42 CTMF-Net). "
             "Thresholds chosen on validation (max Utility).", ""]
    for scen, title in SCENARIOS.items():
        lines += [f"## {title}", "", "| Model | AUROC | AUPRC | F1 | Utility | Runs |", "|---|---|---|---|---|---|"]
        for _, r in t[t.scenario == scen].iterrows():
            cells = " | ".join(fmt(r[f"{m}_mean"], r[f"{m}_sd"]) for m in METRICS)
            lines.append(f"| {r.model} | {cells} | {r.runs} |")
        lines.append("")
    return "\n".join(lines)


# ------------------------------------------------------------------ 2. ablation vs seed range
def ablation(runs) -> pd.DataFrame:
    out = []
    for scen in SCENARIOS:
        full = seeds(runs, MODELS["CTMF-Net"], scen)
        for name, model in ABLATIONS.items():
            r = row(runs, model, scen)
            for m in ("auprc", "utility"):
                f = full[m].astype(float)
                rec = {"scenario": scen, "variant": name, "metric": m, "full_mean": f.mean(), "full_sd": f.std(ddof=1),
                       "full_min": f.min(), "full_max": f.max()}
                if r is None:
                    rec |= {"variant_value": np.nan, "verdict": "not run"}
                else:
                    v = float(r[m])
                    verdict = "below seed range" if v < f.min() else "above seed range" if v > f.max() else "within seed range"
                    rec |= {"variant_value": v, "verdict": verdict}
                out.append(rec)
    return pd.DataFrame(out)


def ablation_md(t) -> str:
    lines = ["# Ablation vs the full CTMF-Net (test set)", "",
             "Each variant is a single run (seed 42). The full model is shown as mean ± SD and min–max over "
             "3 seeds (42, 1, 2). A variant inside the full model's seed range cannot be told apart from "
             "retraining with another seed.", ""]
    for scen, title in SCENARIOS.items():
        lines += [f"## {title}", ""]
        for m, label in (("auprc", "AUPRC"), ("utility", "Utility")):
            s = t[(t.scenario == scen) & (t.metric == m)]
            f = s.iloc[0]
            lines += [f"**{label}**, full CTMF-Net: {f.full_mean:.3f} ± {f.full_sd:.3f} (range {f.full_min:.3f}–{f.full_max:.3f})", "",
                      f"| Variant | {label} | vs full-model seed range |", "|---|---|---|"]
            for _, r in s.iterrows():
                v = "—" if np.isnan(r.variant_value) else f"{r.variant_value:.3f}"
                lines.append(f"| {r.variant} | {v} | {r.verdict} |")
            lines.append("")
    return "\n".join(lines)


# ------------------------------------------------------------------ 3. figures
def fig_models(t) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
    names = list(MODELS)
    short = ["Logistic", "XGBoost", "GRU-D", "CTMF-Net", "CTMF-Net\n+ XGBoost"]
    for i, (m, label) in enumerate((("auprc", "AUPRC"), ("utility", "Utility score"))):
        for j, (scen, title) in enumerate(SCENARIOS.items()):
            ax, s = axes[i, j], t[t.scenario == scen].set_index("model").loc[names]
            mean, sd = s[f"{m}_mean"].to_numpy(), s[f"{m}_sd"].to_numpy()
            ax.bar(short, mean, color=[COLORS.get(n, "#9CA3AF") for n in names], width=0.62,
                   yerr=np.where(np.isnan(sd), 0, sd), capsize=4, error_kw=dict(lw=1, ecolor="#374151"))
            for x, (v, e) in enumerate(zip(mean, np.nan_to_num(sd))):
                ax.text(x, v + e + mean.max() * 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=9.5)
            ax.set_ylim(0, mean.max() * 1.22)
            ax.set_title(f"{title}: {label}", fontsize=11.5)
            ax.tick_params(axis="x", labelsize=9.5)
            ax.grid(axis="y", alpha=0.25)
    fig.text(0.5, -0.01, "Error bars: SD over 3 seeds (GRU-D, CTMF-Net). Other models: single run.",
             ha="center", fontsize=9.5, style="italic")
    fig.tight_layout()
    fig.savefig(FIG / "final_model_comparison.png")
    plt.close(fig)


def fig_ablation(t) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (scen, title) in zip(axes, SCENARIOS.items()):
        s = t[(t.scenario == scen) & (t.metric == "auprc")]
        f = s.iloc[0]
        ax.axvspan(f.full_min, f.full_max, color="#0E7490", alpha=0.15, label="Full CTMF-Net, 3-seed range")
        ax.axvline(f.full_mean, color="#0E7490", lw=1.2, ls="--", label="Full CTMF-Net, mean")
        y = np.arange(len(s))[::-1]
        for yi, (_, r) in zip(y, s.iterrows()):
            if np.isnan(r.variant_value):
                ax.text(f.full_min * 0.02 + 0.002, yi, "not run", va="center", fontsize=9.5, color="#6B7280", style="italic")
                continue
            color = "#B91C1C" if r.verdict.startswith("below") else "#15803D" if r.verdict.startswith("above") else "#6B7280"
            ax.barh(yi, r.variant_value, color=color, height=0.55)
            ax.text(r.variant_value * 0.98, yi, f"{r.variant_value:.3f}", va="center", ha="right", fontsize=9.5,
                    color="white", fontweight="bold")          # inside the bar: never collides with the band
        ax.set_yticks(y, s.variant)
        ax.set_xlim(0, max(s.variant_value.max(), f.full_max) * 1.08)
        ax.set_title(title, fontsize=11.5)
        ax.set_xlabel("Test AUPRC")
        ax.grid(axis="x", alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=2, fontsize=9.5, frameon=False)
    fig.text(0.5, -0.09, "Red = below the seed range, grey = within, green = above. Variants: single run (seed 42).",
             ha="center", fontsize=9.5, style="italic")
    fig.tight_layout()
    fig.savefig(FIG / "ablation_auprc.png")
    plt.close(fig)


def fig_seeds(runs) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for x, name in zip((0, 1.5), ("CTMF-Net", "GRU-D")):   # wide gap: room for labels
        s = seeds(runs, MODELS[name], "cross_hospital")["utility"].astype(float)
        ax.scatter([x] * len(s), s, s=55, color=COLORS[name], zorder=3)
        y_label = None
        for seed, v in s.sort_values(ascending=False).items():   # top to bottom, keep labels >= 0.006 apart
            y_label = v if y_label is None else min(v, y_label - 0.006)
            ax.text(x + 0.2, y_label, f"seed {seed}: {v:.3f}", va="center", fontsize=9)
        ax.hlines(s.mean(), x - 0.15, x + 0.15, color=COLORS[name], lw=2)
        ax.text(x - 0.2, s.mean(), f"mean {s.mean():.3f}", ha="right", va="center", fontsize=9,
                color=COLORS[name], fontweight="bold")
    ax.set_xticks([0, 1.5], ["CTMF-Net", "GRU-D"])
    ax.set_xlim(-0.7, 2.3)
    ax.set_ylabel("Test Utility score")
    ax.set_title("Cross-hospital (A → B): Utility per seed", fontsize=11.5)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "seed_stability.png")
    plt.close(fig)


# ------------------------------------------------------------------ 4. summary
def summary(t, a, runs) -> str:
    def m(model, scen, metric):
        r = t[(t.model == model) & (t.scenario == scen)].iloc[0]
        return r[f"{metric}_mean"], r[f"{metric}_sd"]

    def ab(variant, scen, metric="auprc"):
        return a[(a.variant == variant) & (a.scenario == scen) & (a.metric == metric)].iloc[0]

    c_pr, c_sd = m("CTMF-Net", "main", "auprc"); g_pr, g_sd = m("GRU-D", "main", "auprc")
    c_ut, c_usd = m("CTMF-Net", "main", "utility"); g_ut, g_usd = m("GRU-D", "main", "utility")
    c_auc, _ = m("CTMF-Net", "main", "auroc"); g_auc, _ = m("GRU-D", "main", "auroc")
    cx_ut, cx_usd = m("CTMF-Net", "cross_hospital", "utility"); gx_ut, gx_usd = m("GRU-D", "cross_hospital", "utility")
    cx_auc, _ = m("CTMF-Net", "cross_hospital", "auroc"); gx_auc, _ = m("GRU-D", "cross_hospital", "auroc")
    gx = seeds(runs, MODELS["GRU-D"], "cross_hospital")["utility"].astype(float)
    e_pr, _ = m("CTMF-Net + XGBoost", "main", "auprc"); e_ut, _ = m("CTMF-Net + XGBoost", "main", "utility")
    x_pr, _ = m("XGBoost", "main", "auprc"); x_ut, _ = m("XGBoost", "main", "utility")
    cl, mi, mix = ab("Clinical branch only", "main"), ab("Missingness branch only", "main"), ab("Missingness branch only", "cross_hospital")
    mix_u, clx = ab("Missingness branch only", "cross_hospital", "utility"), ab("Clinical branch only", "cross_hospital")
    clx_u, mi_u = ab("Clinical branch only", "cross_hospital", "utility"), ab("Missingness branch only", "main", "utility")
    small = {v: (ab(v, "main", "auprc"), ab(v, "main", "utility"))           # mask / gap / gate variants, main only
             for v in ("No mask input", "No time-gap input", "Concat fusion (no gate)")}
    small_txt = "; ".join(f"{v.lower()}: AUPRC {p.variant_value:.3f} ({p.verdict}), Utility {u.variant_value:.3f} ({u.verdict})"
                          for v, (p, u) in small.items())
    ex_pr, _ = m("CTMF-Net + XGBoost", "cross_hospital", "auprc"); ex_ut, _ = m("CTMF-Net + XGBoost", "cross_hospital", "utility")
    xx_ut, _ = m("XGBoost", "cross_hospital", "utility")
    return "\n".join([
        "# Final findings (test set, written from results/runs.csv by src/final_report.py)", "",
        f"- **CTMF-Net is level with GRU-D on the main test.** AUPRC {c_pr:.3f} ± {c_sd:.3f} vs {g_pr:.3f} ± {g_sd:.3f}, "
        f"Utility {c_ut:.3f} ± {c_usd:.3f} vs {g_ut:.3f} ± {g_usd:.3f}, AUROC {c_auc:.3f} vs {g_auc:.3f} (3 seeds each). "
        "The gaps are about the size of the seed-to-seed spread.",
        f"- **XGBoost is the strongest single model** on the main test (AUPRC {x_pr:.3f}, Utility {x_ut:.3f}, single run).",
        f"- **The CTMF-Net + XGBoost ensemble is best overall** in both scenarios (main AUPRC {e_pr:.3f}, Utility {e_ut:.3f}; "
        f"cross-hospital AUPRC {ex_pr:.3f}, Utility {ex_ut:.3f}): combining the two is where CTMF-Net adds value.",
        f"- **Cross-hospital, CTMF-Net is more stable across seeds.** Utility {cx_ut:.3f} ± {cx_usd:.3f} vs GRU-D "
        f"{gx_ut:.3f} ± {gx_usd:.3f} (GRU-D seeds range {gx.min():.3f}–{gx.max():.3f}); GRU-D has the higher AUROC "
        f"({gx_auc:.3f} vs {cx_auc:.3f}). Both deep models trail XGBoost on cross-hospital Utility ({xx_ut:.3f}).",
        f"- **All models lose a lot when moved to another hospital** (e.g. CTMF-Net AUPRC {c_pr:.3f} → "
        f"{m('CTMF-Net', 'cross_hospital', 'auprc')[0]:.3f}).",
        f"- **The clinical branch alone is clearly worse on AUPRC**: {cl.variant_value:.3f} on main ({cl.verdict}) and "
        f"{clx.variant_value:.3f} cross-hospital ({clx.verdict}). Exception: its cross-hospital Utility "
        f"({clx_u.variant_value:.3f}) is {clx_u.verdict}.",
        f"- **The missingness branch alone is the best variant cross-hospital**: AUPRC {mix.variant_value:.3f} and Utility "
        f"{mix_u.variant_value:.3f}, {mix.verdict} (full model {mix.full_min:.3f}–{mix.full_max:.3f}). On main it is "
        f"{mi.verdict} on AUPRC ({mi.variant_value:.3f}) but {mi_u.verdict} on Utility ({mi_u.variant_value:.3f}). "
        "Measurement patterns transfer across hospitals better than raw values here.",
        f"- **Mask, time gap and gate are not individually distinguishable from seed noise** (main test only): {small_txt}. "
        "The full model's Utility range is very narrow (SD 0.003), so a value 0.001 below it is not a meaningful difference.",
        "- **Limits of this evidence**: ablation variants are single runs (seed 42); only CTMF-Net and GRU-D have 3 seeds; "
        "the cross-hospital test is not fully blind (the EtCO₂ data issue was found by looking at a test score).",
        "- **Do not compare to the base paper's AUROC (0.832)**: the protocols differ (splits, labels, metric scope).", ""])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    runs = load()
    t, a = main_results(runs), ablation(runs)
    t.round(4).to_csv(OUT / "main_results.csv", index=False)
    a.round(4).to_csv(OUT / "ablation.csv", index=False)
    (OUT / "main_results.md").write_text(main_md(t), encoding="utf-8")
    (OUT / "ablation.md").write_text(ablation_md(a), encoding="utf-8")
    (OUT / "summary.md").write_text(summary(t, a, runs), encoding="utf-8")
    fig_models(t)
    fig_ablation(a)
    fig_seeds(runs)
    print("wrote", *sorted(p.name for p in OUT.iterdir()), "+ 3 figures in results/figures/")


if __name__ == "__main__":
    main()
