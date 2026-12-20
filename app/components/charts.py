"""Every Plotly figure of the dashboard. All of them use the shared 'ctmf' template
(components/theme.py), so fonts, grid and colours match across pages."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from components.data import pretty
from components.theme import (CLINICAL, GRID, LOWERS, MUTED, NEUTRAL, PATTERN, PRIMARY, PRIMARY_LIGHT, RAISES,
                              TEXT, TIER)

FUTURE = dict(fillcolor="#94A3B8", opacity=0.13, line_width=0, layer="below")
SHORT = {"Logistic Regression": "Logistic<br>Regression", "CTMF-Net + XGBoost": "CTMF-Net<br>+ XGBoost"}


def _future(fig, now, last, label: bool = True) -> None:
    """Grey out the hours the replay has not reached yet."""
    if now < last:
        fig.add_vrect(x0=now + 0.5, x1=last + 0.5, **FUTURE)
        if label:
            fig.add_annotation(x=(now + last + 1) / 2, y=1, yref="paper", yanchor="bottom", text="not yet observed",
                               showarrow=False, font=dict(size=11, color=MUTED))


# ------------------------------------------------------------ patient monitor
def risk_chart(p: pd.DataFrame, i: int, meta: dict, cfg: dict) -> go.Figure:
    """Calibrated risk up to the replay hour, tier bands, threshold, alerts and (retrospective) onset."""
    first, last, now = int(p["iculos"].iloc[0]), int(p["iculos"].iloc[-1]), int(p["iculos"].iloc[i])
    seen = p.iloc[: i + 1]
    top = max(p["risk"].max() * 1.25, cfg["high"] * 1.6) * 100
    fig = go.Figure()
    for name, lo, hi in (("Low", 0, cfg["medium"]), ("Medium", cfg["medium"], cfg["high"]), ("High", cfg["high"], top / 100)):
        fig.add_hrect(y0=lo * 100, y1=hi * 100, fillcolor=TIER[name], opacity=0.07, line_width=0, layer="below")
        fig.add_annotation(x=1.005, xref="paper", y=(lo + hi) * 50, text=f"<b>{name}</b>", showarrow=False,
                           xanchor="left", font=dict(color=TIER[name], size=11))
    fig.add_hline(y=cfg["threshold"] * 100, line_dash="dash", line_color=MUTED, line_width=1.2)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=f"Alert threshold ({cfg['threshold']:.1%})",
                             line=dict(color=MUTED, dash="dash", width=1.2)))          # legend entry only
    if meta["onset_hour"] is not None:                   # ground truth, shown for evaluation
        onset = meta["onset_hour"] + first
        fig.add_vrect(x0=max(onset - 6, first), x1=min(onset, last + 0.5), fillcolor=TEXT, opacity=0.06, line_width=0, layer="below")
        fig.add_vline(x=onset, line_dash="dot", line_color=TEXT, line_width=1.5)
        fig.add_annotation(x=onset, y=1, yref="paper", text="sepsis onset", showarrow=False, xanchor="right",
                           yanchor="top", xshift=-4, font=dict(size=11, color=TEXT))
    _future(fig, now, last)

    fig.add_trace(go.Scatter(x=seen["iculos"], y=seen["risk"] * 100, mode="lines", name="Risk",
                             line=dict(color=PRIMARY, width=2.5), fill="tozeroy", fillcolor="rgba(15,118,110,0.08)",
                             hovertemplate="ICU hour %{x}<br>Risk <b>%{y:.1f}%</b><extra></extra>"))
    for tier, color in TIER.items():
        a = seen[seen["alert"] & (seen["tier"] == tier)]
        fig.add_trace(go.Scatter(x=a["iculos"], y=a["risk"] * 100, mode="markers", name=f"{tier} alert",
                                 marker=dict(size=12, color=color, line=dict(color="#FFFFFF", width=2)),
                                 hovertemplate=f"<b>{tier}-priority alert</b><br>ICU hour %{{x}}<br>Risk %{{y:.1f}}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=[now], y=[seen["risk"].iloc[-1] * 100], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(size=9, color="#FFFFFF", line=dict(color=PRIMARY, width=3))))
    fig.update_layout(height=340, margin=dict(l=8, r=64, t=36, b=8), hovermode="closest",
                      legend=dict(y=1.08, x=0, yanchor="bottom"),
                      xaxis=dict(title="ICU hour", range=[first - 0.5, last + 0.5]),
                      yaxis=dict(title="Calibrated risk", range=[0, top], ticksuffix="%"))
    return fig


def sparkline(p: pd.DataFrame, i: int, var: str, normal: tuple) -> go.Figure:
    """Tiny trend of one vital; gaps where it was not measured; grey band = typical adult range."""
    first, last = int(p["iculos"].iloc[0]), int(p["iculos"].iloc[-1])
    values = p[var].dropna()
    lo = min(values.min() if len(values) else normal[0], normal[0])
    hi = max(values.max() if len(values) else normal[1], normal[1])
    pad = (hi - lo) * 0.12
    seen = p.iloc[: i + 1]
    fig = go.Figure()
    fig.add_hrect(y0=normal[0], y1=normal[1], fillcolor=MUTED, opacity=0.09, line_width=0, layer="below")
    _future(fig, int(p["iculos"].iloc[i]), last, label=False)
    fig.add_trace(go.Scatter(x=seen["iculos"], y=seen[var], mode="lines+markers", connectgaps=False,
                             line=dict(color=PRIMARY, width=1.8), marker=dict(size=3.5, color=PRIMARY),
                             hovertemplate="ICU hour %{x}: <b>%{y}</b><extra></extra>"))
    fig.update_layout(height=86, margin=dict(l=0, r=0, t=2, b=2), showlegend=False,
                      xaxis=dict(visible=False, range=[first - 0.5, last + 0.5]),
                      yaxis=dict(visible=False, range=[lo - pad, hi + pad]))
    return fig


def measured_heatmap(p: pd.DataFrame, i: int, vitals: list, labs: list) -> go.Figure:
    """Rows = variables, columns = hours, filled = measured. Future hours are left empty."""
    variables = vitals + labs
    first, last = int(p["iculos"].iloc[0]), int(p["iculos"].iloc[-1])
    z = p[[f"mask_{v}" for v in variables]].to_numpy(float).T.copy()     # copy: cached data is read-only
    z[:, i + 1:] = np.nan
    state = np.where(z == 1, "measured", "not measured")
    names = [pretty(v) for v in variables]
    text = [[f"{n} · ICU hour {h}: {s}" for h, s in zip(p["iculos"], row)] for n, row in zip(names, state)]
    fig = go.Figure(go.Heatmap(z=z, x=p["iculos"], y=list(range(len(variables))), zmin=0, zmax=1, showscale=False,
                               colorscale=[[0, "#EEF2F7"], [1, PRIMARY]], xgap=1, ygap=1,
                               text=text, hovertemplate="%{text}<extra></extra>"))
    fig.add_hline(y=len(vitals) - 0.5, line_color=TEXT, line_width=1)
    for label, mid in (("VITALS", (len(vitals) - 1) / 2), ("LABS", len(vitals) + (len(labs) - 1) / 2)):
        fig.add_annotation(x=1.01, xref="paper", y=mid, text=f"<b>{label}</b>", showarrow=False, textangle=90,
                           font=dict(size=10, color=MUTED), xanchor="left")
    _future(fig, int(p["iculos"].iloc[i]), last, label=False)
    fig.update_layout(height=470, margin=dict(l=8, r=28, t=8, b=8),
                      xaxis=dict(title="ICU hour", range=[first - 0.5, last + 0.5], showgrid=False),
                      yaxis=dict(tickvals=list(range(len(variables))), ticktext=names, autorange="reversed",
                                 showgrid=False, tickfont=dict(size=10, color=TEXT)))
    return fig


def shap_bar(items: list) -> go.Figure:
    """Top-5 inputs at one hour: red pushes the risk up, blue pulls it down."""
    items = sorted(items, key=lambda d: abs(d["value"]))              # largest ends up on top
    values = [d["value"] for d in items]
    fig = go.Figure(go.Bar(x=values, y=[pretty(d["feature"]) for d in items], orientation="h",
                           marker_color=[RAISES if v > 0 else LOWERS for v in values], marker_line_width=0,
                           text=[f"{v:+.3f}" for v in values], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:+.4f}<extra></extra>"))
    span = max(abs(v) for v in values) * 2.3          # room for the value labels on both sides
    fig.add_vline(x=0, line_color=MUTED, line_width=1)
    fig.update_layout(height=230, margin=dict(l=8, r=8, t=8, b=8), bargap=0.35,
                      xaxis=dict(title="SHAP value", range=[-span, span], zeroline=False),
                      yaxis=dict(tickfont=dict(size=12, color=TEXT)))
    return fig


def gate_gauge(g: float) -> go.Figure:
    """Gate value as a dial: right = clinical values, left = measurement patterns."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=g * 100, number=dict(suffix="%", font=dict(size=30, color=TEXT)),
        gauge=dict(axis=dict(range=[0, 100], showticklabels=False, ticks=""),
                   bar=dict(color=CLINICAL, thickness=0.28),
                   steps=[dict(range=[0, 50], color="#EDE9FE"), dict(range=[50, 100], color="#CCFBF1")],
                   threshold=dict(line=dict(color=TEXT, width=2), thickness=0.8, value=50), borderwidth=0)))
    for x, text, color in ((0.0, "◀ measurement patterns", PATTERN), (1.0, "clinical values ▶", CLINICAL)):
        fig.add_annotation(x=x, y=-0.02, xref="paper", yref="paper", text=f"<b>{text}</b>", showarrow=False,
                           xanchor="left" if x == 0 else "right", yanchor="top", font=dict(size=11, color=color))
    fig.update_layout(height=200, margin=dict(l=24, r=24, t=16, b=26))
    return fig


# --------------------------------------------------------- model performance
def metric_bars(models: list, metric: str, title: str) -> go.Figure:
    """One metric, five models, 95% CI whiskers when available. CTMF-Net and the ensemble in teal."""
    color = {"CTMF-Net": PRIMARY, "CTMF-Net + XGBoost": PRIMARY_LIGHT}
    ci = f"{metric}_lo" in models[0]
    y = [m[metric] for m in models]
    fig = go.Figure(go.Bar(
        x=[SHORT.get(m["name"], m["name"]) for m in models], y=y,
        marker_color=[color.get(m["name"], NEUTRAL) for m in models], marker_line_width=0,
        error_y=dict(type="data", symmetric=False, color=MUTED, thickness=1.2, width=4,
                     array=[m[f"{metric}_hi"] - m[metric] for m in models] if ci else None,
                     arrayminus=[m[metric] - m[f"{metric}_lo"] for m in models] if ci else None),
        text=[f"{v:.3f}" for v in y], textposition="inside", insidetextanchor="end",
        textfont=dict(size=11, color=["#FFFFFF" if m["name"] in color else TEXT for m in models]),
        hovertemplate="%{x}<br>" + title + " <b>%{y:.4f}</b><extra></extra>"))
    top = max((m[f"{metric}_hi"] if ci else m[metric]) for m in models)
    low = min(y)
    floor = 0 if metric != "auroc" else max(0, low - (top - low) * 1.5 - 0.02)   # AUROC: zoom so differences show
    fig.update_layout(height=300, margin=dict(l=8, r=8, t=40, b=8), bargap=0.35, showlegend=False,
                      title=dict(text=f"<b>{title}</b>", font=dict(size=14), x=0, y=0.98),
                      yaxis=dict(range=[floor, top * 1.06]), xaxis=dict(tickfont=dict(size=11, color=TEXT)))
    return fig


def alert_burden(alerts: dict) -> go.Figure:
    """Alerts per 1000 patient-hours, every hour vs prioritised (cooldown + tiers)."""
    fig = go.Figure()
    for rule, label, color in (("every_hour", "Alert every hour above threshold", NEUTRAL),
                               ("prioritized", "Prioritised (6-h cooldown + tiers)", PRIMARY)):
        vals = [next(r for r in rows if r["rule"] == rule)["alerts_per_1000h"] for rows in alerts.values()]
        fig.add_trace(go.Bar(x=list(alerts), y=vals, name=label, marker_color=color, marker_line_width=0,
                             text=[f"{v:.0f}" for v in vals], textposition="outside", cliponaxis=False,
                             hovertemplate="%{x}: <b>%{y:.1f}</b> alerts per 1000 patient-hours<extra></extra>"))
    fig.update_layout(height=300, barmode="group", bargap=0.3, bargroupgap=0.08, margin=dict(l=8, r=8, t=48, b=8),
                      legend=dict(y=1.04), yaxis=dict(title="Alerts per 1000 patient-hours"),
                      xaxis=dict(tickfont=dict(size=12, color=TEXT)))
    return fig


# ------------------------------------------------------------ explainability
def shap_donut(share: dict) -> go.Figure:
    labels = list(share)
    fig = go.Figure(go.Pie(labels=[l.capitalize() for l in labels], values=[share[l] for l in labels], hole=0.64,
                           sort=False, direction="clockwise",
                           marker=dict(colors=[CLINICAL if l == "clinical values" else PATTERN for l in labels],
                                       line=dict(color="#FFFFFF", width=3)),
                           textinfo="percent", textfont=dict(size=13, color="#FFFFFF"),
                           hovertemplate="%{label}: <b>%{percent}</b> of total |SHAP|<extra></extra>"))
    fig.update_layout(height=300, margin=dict(l=8, r=8, t=8, b=8), legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"),
                      annotations=[dict(text="share of<br>importance", showarrow=False, font=dict(size=12, color=MUTED))])
    return fig


def top_features(table: pd.DataFrame, n: int = 12) -> go.Figure:
    top = table.head(n).iloc[::-1]
    fig = go.Figure(go.Bar(x=top["importance"], y=[pretty(f) for f in top["feature"]], orientation="h",
                           marker_color=[CLINICAL if g == "clinical values" else PATTERN for g in top["group"]],
                           marker_line_width=0, hovertemplate="%{y}: mean |SHAP| %{x:.4f}<extra></extra>"))
    fig.update_layout(height=40 + 26 * n, margin=dict(l=8, r=8, t=8, b=8), bargap=0.3,
                      xaxis=dict(title="Mean |SHAP| on the last-hour risk"), yaxis=dict(tickfont=dict(size=12, color=TEXT)))
    return fig


def gate_over_time(rows: list) -> go.Figure:
    """Mean gate per ICU-time bucket with the middle 50% of hours as whiskers."""
    buckets = [r for r in rows if r["group"].startswith("ICU hours")]
    x = [r["group"].replace("ICU hours ", "") + " h" for r in buckets]
    y = [r["mean_g"] for r in buckets]
    fig = go.Figure(go.Scatter(
        x=x, y=y, mode="lines+markers+text", line=dict(color=PRIMARY, width=2.5), marker=dict(size=10, color=PRIMARY),
        text=[f"{v:.3f}" for v in y], textposition="middle left", textfont=dict(size=11), cliponaxis=False,
        error_y=dict(type="data", symmetric=False, array=[r["q75"] - r["mean_g"] for r in buckets],
                     arrayminus=[r["mean_g"] - r["q25"] for r in buckets], color=NEUTRAL, thickness=1.5, width=6),
        hovertemplate="ICU hours %{x}<br>mean gate <b>%{y:.3f}</b><extra></extra>"))
    fig.add_hline(y=0.5, line_dash="dash", line_color=MUTED, line_width=1)
    fig.add_annotation(x=1, xref="paper", y=0.5, text="equal reliance", showarrow=False, yanchor="top",
                       xanchor="right", font=dict(size=11, color=MUTED))
    fig.update_layout(height=320, margin=dict(l=8, r=8, t=16, b=8), showlegend=False,
                      xaxis=dict(title="Time in ICU", tickfont=dict(size=12, color=TEXT)),
                      yaxis=dict(title="Mean gate  (↑ clinical · ↓ patterns)", range=[0.46, 0.66]))
    return fig
