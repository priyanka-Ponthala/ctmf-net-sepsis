"""One place for the look of the dashboard ("dark ICU monitor"): colours, CSS and the shared
Plotly template. Change a colour here and every page and chart follows."""
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

BG, SIDEBAR, CARD, BORDER = "#0B1220", "#0F172A", "#111A2E", "#1E293B"
TEXT, MUTED, GRID = "#E2E8F0", "#94A3B8", "#1E293B"
INK = "#0B1220"              # dark text on bright badges and buttons
PRIMARY = "#22D3EE"          # cyan: CTMF-Net, buttons, active items
PRIMARY_LIGHT = "#67E8F9"    # light cyan: the CTMF-Net + XGBoost ensemble
NEUTRAL = "#334155"          # the other models
CLINICAL, PATTERN = PRIMARY, "#A78BFA"                              # the two CTMF-Net branches
RAISES, LOWERS = "#F87171", "#60A5FA"                               # SHAP: pushes risk up / down
GOOD = "#4ADE80"
# Risk levels, used EVERYWHERE (KPI, chart bands, alert markers, legends).
LEVELS = {"Normal": "#64748B", "Low priority": "#FACC15", "Medium priority": "#FB923C", "High priority": "#F87171"}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
/* Inter everywhere, except Streamlit's icon font (icons are drawn as ligature text) */
.stApp, .stApp p, .stApp div, .stApp label, .stApp li, .stApp td, .stApp th, .stApp button, .stApp input,
.stApp span:not([data-testid="stIconMaterial"]) {{ font-family: 'Inter', sans-serif !important; }}
[data-testid="stIconMaterial"] {{ font-family: 'Material Symbols Rounded' !important; }}
.stApp {{ font-size: 14px; color: {TEXT}; background: {BG}; }}
/* Hide Streamlit's own chrome: menu, footer, Deploy button, coloured top line */
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stAppDeployButton"], .stDeployButton,
[data-testid="stDecoration"], [data-testid="stStatusWidget"] {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 1rem; max-width: 1440px; }}
[data-testid="stSidebar"] {{ background: {SIDEBAR}; border-right: 1px solid {BORDER}; min-width: 340px !important; }}
.stApp a {{ color: {PRIMARY}; }}
/* Cards: every st.container(key="card_...") becomes a dark rounded card */
[class*="st-key-card"] {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 14px;
    box-shadow: 0 8px 24px rgba(0,0,0,.35); padding: 16px 20px 22px 20px; }}
/* Primary buttons: cyan with dark text (white on cyan is hard to read) */
[data-testid="stBaseButton-primary"] {{ background: {PRIMARY} !important; border-color: {PRIMARY} !important; color: {INK} !important; font-weight: 700; }}
[data-testid="stBaseButton-primary"] p {{ color: {INK} !important; }}
.page-title {{ font-size: 28px !important; font-weight: 800; color: {TEXT}; margin: 0; line-height: 1.2; letter-spacing: -.01em; }}
.page-sub {{ font-size: 14px !important; color: {MUTED}; margin: 4px 0 18px 0; }}
.section {{ font-size: 18px !important; font-weight: 700; color: {TEXT}; margin: 0 0 2px 0; }}
.section-sub {{ font-size: 13px !important; color: {MUTED}; margin: 0 0 8px 0; }}
.kpi {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 14px; padding: 14px 16px;
    box-shadow: 0 8px 24px rgba(0,0,0,.35); height: 128px; margin-bottom: 22px; overflow: hidden; }}
.kpi-label {{ font-size: 12px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: {MUTED}; }}
.kpi-value {{ font-size: 30px; font-weight: 800; color: {TEXT}; margin-top: 4px; line-height: 1.15;
    font-variant-numeric: tabular-nums; }}
.vital-value {{ font-size: 22px; font-weight: 800; color: {TEXT}; font-variant-numeric: tabular-nums; }}
.kpi-sub {{ font-size: 12px; color: {MUTED}; margin-top: 4px; }}
.badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; color: {INK}; }}
.badge-lg {{ font-size: 16px; padding: 5px 14px; }}
.info-row {{ display: flex; justify-content: space-between; padding: 6px 0; border-bottom: 1px solid {BORDER}; font-size: 13px; }}
.info-row span:first-child {{ color: {MUTED}; }}
.info-row span:last-child {{ font-weight: 600; color: {TEXT}; }}
.callout {{ background: rgba(34,211,238,.07); border-left: 4px solid {PRIMARY}; border-radius: 8px; padding: 10px 14px;
    font-size: 13.5px; color: {TEXT}; margin: 6px 0 10px 0; }}
.callout b {{ color: {PRIMARY_LIGHT}; }}
table.results {{ width: 100%; border-collapse: collapse; font-size: 13.5px; font-variant-numeric: tabular-nums; }}
table.results th {{ text-align: right; color: {MUTED}; font-weight: 600; font-size: 12px; text-transform: uppercase;
    letter-spacing: .04em; padding: 8px 10px; border-bottom: 2px solid {BORDER}; }}
table.results td {{ text-align: right; padding: 9px 10px; border-bottom: 1px solid {BORDER}; white-space: nowrap; color: {TEXT}; }}
table.results th:first-child, table.results td:first-child {{ text-align: left; }}
table.results tr.hl td:first-child {{ box-shadow: inset 3px 0 0 {PRIMARY}; font-weight: 700; }}
table.results b {{ color: {PRIMARY_LIGHT}; }}
table.results .ci {{ color: {MUTED}; font-size: 11.5px; }}
.footer {{ margin-top: 28px; padding: 12px 0 4px 0; border-top: 1px solid {BORDER}; color: {MUTED}; font-size: 12px; text-align: center; }}
.arch {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
.arch-box {{ border-radius: 10px; padding: 12px 14px; font-size: 13px; line-height: 1.5; color: {TEXT}; }}
.arch-step {{ font-size: 12px; color: {MUTED}; }}
.brand {{ padding: 4px 0 14px 0; margin-bottom: 8px; border-bottom: 1px solid {BORDER}; }}
.brand-title {{ font-size: 22px; font-weight: 800; color: {PRIMARY}; letter-spacing: -.01em; }}
.brand-sub {{ font-size: 12.5px; color: {MUTED}; margin-top: 2px; }}
.hour-label {{ font-size: 13px; color: {MUTED}; text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
.hour-label b {{ color: {TEXT}; font-size: 15px; }}
.live {{ display: inline-flex; align-items: center; gap: 7px; color: {PRIMARY}; font-weight: 700; font-size: 11.5px;
    letter-spacing: .1em; }}
.live-dot {{ width: 9px; height: 9px; border-radius: 50%; background: {PRIMARY}; animation: pulse 1.2s infinite; }}
@keyframes pulse {{ 0% {{ box-shadow: 0 0 0 0 rgba(34,211,238,.7); }} 70% {{ box-shadow: 0 0 0 9px rgba(34,211,238,0); }}
    100% {{ box-shadow: 0 0 0 0 rgba(34,211,238,0); }} }}
[data-testid="stExpander"] details {{ border-color: {BORDER} !important; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def _register_template() -> None:
    axis = dict(gridcolor=GRID, linecolor=BORDER, zeroline=False, ticks="", title_font=dict(size=12, color=MUTED),
                tickfont=dict(size=11, color=MUTED))
    pio.templates["ctmf"] = go.layout.Template(layout=dict(
        font=dict(family="Inter, sans-serif", size=12, color=TEXT),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=[PRIMARY, PRIMARY_LIGHT, NEUTRAL, PATTERN],
        xaxis=axis, yaxis=axis,
        hoverlabel=dict(bgcolor=SIDEBAR, bordercolor=BORDER, font=dict(family="Inter, sans-serif", size=12, color=TEXT)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=12, color=TEXT),
                    bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=8, r=8, t=28, b=8)))
    pio.templates.default = "plotly_dark+ctmf"


_register_template()
PLOTLY_CONFIG = {"displayModeBar": False}
