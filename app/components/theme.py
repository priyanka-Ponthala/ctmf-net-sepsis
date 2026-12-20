"""One place for the look of the dashboard: colours, CSS and the shared Plotly template.
Change a colour here and every page and chart follows."""
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

PRIMARY = "#0F766E"          # deep teal: CTMF-Net, buttons, highlights
PRIMARY_LIGHT = "#14B8A6"    # lighter teal: the CTMF-Net + XGBoost ensemble
TEXT = "#1E293B"             # dark slate
MUTED = "#64748B"            # secondary text
GRID = "#E2E8F0"             # grid lines and card borders
BG = "#F7F9FC"
NEUTRAL = "#CBD5E1"          # the other models
TIER = {"Low": "#16A34A", "Medium": "#F59E0B", "High": "#DC2626"}   # used EVERYWHERE for risk tiers
RAISES, LOWERS = "#DC2626", "#2563EB"                               # SHAP: pushes risk up / down
CLINICAL, PATTERN = PRIMARY, "#7C3AED"                              # the two CTMF-Net branches

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
/* Inter everywhere, except Streamlit's icon font (icons are drawn as ligature text) */
.stApp, .stApp p, .stApp div, .stApp label, .stApp li, .stApp td, .stApp th, .stApp button, .stApp input,
.stApp span:not([data-testid="stIconMaterial"]) {{ font-family: 'Inter', sans-serif !important; }}
[data-testid="stIconMaterial"] {{ font-family: 'Material Symbols Rounded' !important; }}
.stApp {{ font-size: 14px; color: {TEXT}; }}
/* Hide Streamlit's own chrome: menu, footer, Deploy button, coloured top line */
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stAppDeployButton"], .stDeployButton,
[data-testid="stDecoration"], [data-testid="stStatusWidget"] {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 1rem; max-width: 1440px; }}
/* Cards: every st.container(key="card_...") becomes a white rounded card */
[class*="st-key-card"] {{ background: #FFFFFF; border: 1px solid {GRID}; border-radius: 12px;
    box-shadow: 0 1px 2px rgba(15,23,42,.05), 0 6px 16px rgba(15,23,42,.05); padding: 16px 20px 22px 20px; }}
.page-title {{ font-size: 28px !important; font-weight: 700; color: {TEXT}; margin: 0; line-height: 1.2; }}
.page-sub {{ font-size: 14px !important; color: {MUTED}; margin: 4px 0 18px 0; }}
.section {{ font-size: 18px !important; font-weight: 600; color: {TEXT}; margin: 0 0 2px 0; }}
.section-sub {{ font-size: 13px !important; color: {MUTED}; margin: 0 0 8px 0; }}
.kpi {{ background: #FFFFFF; border: 1px solid {GRID}; border-radius: 12px; padding: 14px 16px;
    box-shadow: 0 1px 2px rgba(15,23,42,.05), 0 6px 16px rgba(15,23,42,.05); height: 128px; margin-bottom: 22px; overflow: hidden; }}
.kpi-label {{ font-size: 12px; font-weight: 600; letter-spacing: .04em; text-transform: uppercase; color: {MUTED}; }}
.kpi-value {{ font-size: 26px; font-weight: 700; color: {TEXT}; margin-top: 6px; line-height: 1.15; }}
.kpi-sub {{ font-size: 12px; color: {MUTED}; margin-top: 4px; }}
.badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; color: #FFFFFF; }}
.badge-lg {{ font-size: 20px; padding: 4px 14px; }}
.info-row {{ display: flex; justify-content: space-between; padding: 6px 0; border-bottom: 1px solid {GRID}; font-size: 13px; }}
.info-row span:first-child {{ color: {MUTED}; }}
.info-row span:last-child {{ font-weight: 600; }}
.callout {{ background: #F0FDFA; border-left: 4px solid {PRIMARY}; border-radius: 8px; padding: 10px 14px;
    font-size: 13.5px; color: {TEXT}; margin: 6px 0 4px 0; }}
.callout-warn {{ background: #FFFBEB; border-left-color: {TIER["Medium"]}; }}
table.results {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
table.results th {{ text-align: right; color: {MUTED}; font-weight: 600; font-size: 12px; text-transform: uppercase;
    letter-spacing: .03em; padding: 8px 10px; border-bottom: 2px solid {GRID}; }}
table.results td {{ text-align: right; padding: 9px 10px; border-bottom: 1px solid {GRID}; white-space: nowrap; }}
table.results th:first-child, table.results td:first-child {{ text-align: left; }}
table.results tr.hl td:first-child {{ box-shadow: inset 3px 0 0 {PRIMARY}; font-weight: 600; }}
table.results .ci {{ color: {MUTED}; font-size: 11.5px; }}
.footer {{ margin-top: 28px; padding: 12px 0 4px 0; border-top: 1px solid {GRID}; color: {MUTED}; font-size: 12px; text-align: center; }}
.arch {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
.arch-box {{ border-radius: 10px; padding: 12px 14px; font-size: 13px; line-height: 1.5; }}
.arch-step {{ font-size: 12px; color: {MUTED}; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def _register_template() -> None:
    axis = dict(gridcolor=GRID, linecolor=GRID, zeroline=False, ticks="", title_font=dict(size=12, color=MUTED),
                tickfont=dict(size=11, color=MUTED))
    pio.templates["ctmf"] = go.layout.Template(layout=dict(
        font=dict(family="Inter, sans-serif", size=12, color=TEXT),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=[PRIMARY, PRIMARY_LIGHT, NEUTRAL, PATTERN],
        xaxis=axis, yaxis=axis,
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=GRID, font=dict(family="Inter, sans-serif", size=12, color=TEXT)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=12)),
        margin=dict(l=8, r=8, t=28, b=8)))
    pio.templates.default = "plotly_white+ctmf"


_register_template()
PLOTLY_CONFIG = {"displayModeBar": False}
