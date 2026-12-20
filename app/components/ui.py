"""Small HTML building blocks: headers, KPI cards, badges, footer."""
import streamlit as st

from components.theme import LEVELS, MUTED, TEXT


def header(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="page-title">{title}</div><div class="page-sub">{subtitle}</div>', unsafe_allow_html=True)


def section(title: str, subtitle: str = "") -> None:
    sub = f'<div class="section-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="section">{title}</div>{sub}', unsafe_allow_html=True)


def badge(text: str, color: str, large: bool = False) -> str:
    return f'<span class="badge{" badge-lg" if large else ""}" style="background:{color}">{text}</span>'


def level_badge(level: str, large: bool = False) -> str:
    color = LEVELS[level]
    style = f"background:{color}" + (f";color:{TEXT}" if level == "Normal" else "")   # light text on slate
    return f'<span class="badge{" badge-lg" if large else ""}" style="{style}">{level}</span>'


def kpi(label: str, value: str, sub: str = "", value_is_html: bool = False) -> None:
    body = value if value_is_html else f'<div class="kpi-value">{value}</div>'
    if value_is_html:
        body = f'<div style="margin-top:8px">{value}</div>'
    st.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div>{body}<div class="kpi-sub">{sub}</div></div>',
                unsafe_allow_html=True)


def info_rows(rows: dict) -> None:
    html = "".join(f'<div class="info-row"><span>{k}</span><span>{v}</span></div>' for k, v in rows.items())
    st.markdown(html, unsafe_allow_html=True)


def callout(text: str, warn: bool = False) -> None:
    st.markdown(f'<div class="callout{" callout-warn" if warn else ""}">{text}</div>', unsafe_allow_html=True)


def brand() -> None:
    st.markdown('<div class="brand"><div class="brand-title">🩺 CTMF-Net</div>'
                '<div class="brand-sub">Sepsis Early Warning · Research demo</div></div>', unsafe_allow_html=True)


def footer() -> None:
    st.markdown('<div class="footer">⚠ Research prototype, not for clinical use. &nbsp;·&nbsp; '
                'CTMF-Net · PhysioNet/CinC 2019 Sepsis Challenge data (CC BY 4.0)</div>', unsafe_allow_html=True)


def muted(text: str) -> None:
    st.markdown(f'<span style="color:{MUTED};font-size:12.5px">{text}</span>', unsafe_allow_html=True)
