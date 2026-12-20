"""CTMF-Net dashboard: entry point.   streamlit run app/streamlit_app.py

Reads only precomputed files in app/demo_data/ (made by app/precompute_demo.py):
no model is trained or run here. Each page lives in app/views/, shared styling and
charts in app/components/.
"""
import streamlit as st

from components import ui
from components.theme import inject_css

st.set_page_config(page_title="CTMF-Net · Sepsis Risk Monitor", page_icon="🩺", layout="wide",
                   initial_sidebar_state="expanded")
inject_css()

pages = [
    st.Page("views/monitor.py", title="Patient Monitor", icon=":material/monitor_heart:", default=True),
    st.Page("views/performance.py", title="Model Performance", icon=":material/leaderboard:", url_path="performance"),
    st.Page("views/explainability.py", title="Explainability", icon=":material/psychology:", url_path="explainability"),
    st.Page("views/about.py", title="About", icon=":material/info:", url_path="about"),
]
nav = st.navigation(pages, position="hidden")        # hidden: we draw it ourselves, under the brand
with st.sidebar:
    ui.brand()
    for page in pages:
        st.page_link(page)
nav.run()
