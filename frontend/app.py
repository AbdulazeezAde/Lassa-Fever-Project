"""Streamlit multi-page entrypoint."""

import importlib.util
import os

import streamlit as st

st.set_page_config(
    page_title="Lassa Fever Prediction System",
    page_icon="LF",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .stApp, .main, section[data-testid="stSidebar"] {
      background-color: #ffffff !important;
  }
  section[data-testid="stSidebar"] {
      background-color: #f8fafc !important;
      border-right: 1px solid #e2e8f0;
  }
  .block-container { padding-top: 1.5rem; }
  div[data-testid="metric-container"] {
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      padding: 1rem;
  }
  .risk-low { color: #16a34a; font-weight: 700; }
  .risk-moderate { color: #d97706; font-weight: 700; }
  .risk-high { color: #dc2626; font-weight: 700; }
  .risk-critical { color: #7c3aed; font-weight: 700; }
  h2 { color: #1e293b; border-bottom: 2px solid #e2e8f0; padding-bottom: 0.3rem; }
  h3 { color: #334155; }
</style>
""", unsafe_allow_html=True)

PAGES = {
    "Home": "pages/home.py",
    "Forecast": "pages/forecast.py",
    "Geographic": "pages/geographic.py",
    "Analytics": "pages/analytics.py",
}

with st.sidebar:
    st.image("https://ncdc.gov.ng/themes/common/img/NCDC-logo.png", width=120)
    st.title("Lassa Fever\nPrediction System")
    st.markdown("---")
    selection = st.radio("Navigate", list(PAGES.keys()), label_visibility="collapsed")
    st.markdown("---")
    st.caption("Built for NCDC - Nigeria")
    st.caption("Data source: CSV")
    st.caption("Models: RF + XGBoost")

page_file = os.path.join(os.path.dirname(__file__), PAGES[selection])
spec = importlib.util.spec_from_file_location("page_module", page_file)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

