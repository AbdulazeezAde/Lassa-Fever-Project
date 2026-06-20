"""Thin wrapper around the FastAPI backend."""

import os

import requests
import streamlit as st
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")


def _session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=0.5, status_forcelist=[500, 502, 503, 504])
    session.mount("http://", HTTPAdapter(max_retries=retry))
    return session


@st.cache_data(ttl=60)
def get_summary() -> dict:
    try:
        response = _session().get(f"{BACKEND_URL}/cases/summary", timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception:
        return {}


@st.cache_data(ttl=60)
def get_cases(state=None, year=None, epi_week=None) -> list:
    params = {}
    if state:
        params["state"] = state
    if year:
        params["year"] = year
    if epi_week:
        params["epi_week"] = epi_week
    try:
        response = _session().get(f"{BACKEND_URL}/cases/", params=params, timeout=15)
        response.raise_for_status()
        return response.json()
    except Exception:
        return []


@st.cache_data(ttl=60)
def get_forecast(model_name="random_forest", forecast_period="4w", state=None) -> list:
    params = {"model_name": model_name, "forecast_period": forecast_period}
    if state:
        params["state"] = state
    try:
        response = _session().get(f"{BACKEND_URL}/forecast/", params=params, timeout=15)
        response.raise_for_status()
        return response.json()
    except Exception:
        return []


@st.cache_data(ttl=60)
def get_risk() -> list:
    try:
        response = _session().get(f"{BACKEND_URL}/risk/", timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception:
        return []


@st.cache_data(ttl=120)
def get_metrics() -> dict:
    try:
        response = _session().get(f"{BACKEND_URL}/metrics/", timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception:
        return {}


def trigger_prediction() -> dict:
    try:
        response = _session().post(f"{BACKEND_URL}/forecast/predict", timeout=30)
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        return {"error": str(exc)}


@st.cache_data(ttl=60)
def get_map_risk(year=None, epi_week=None) -> dict:
    params = {}
    if year:
        params["year"] = year
    if epi_week:
        params["epi_week"] = epi_week
    try:
        response = _session().get(f"{BACKEND_URL}/maps/risk-choropleth", params=params, timeout=15)
        response.raise_for_status()
        return response.json()
    except Exception:
        return {"data": [], "legend": {}}


@st.cache_data(ttl=60)
def get_state_time_series(state: str) -> dict:
    try:
        response = _session().get(f"{BACKEND_URL}/maps/time-series-by-state", params={"state": state}, timeout=15)
        response.raise_for_status()
        return response.json()
    except Exception:
        return {}

