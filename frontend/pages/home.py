"""Home page - current outbreak summary, national trend, live risk level."""

import os
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from frontend.components.api_client import get_cases, get_forecast, get_risk, get_summary

RISK_COLORS = {"Low": "#16a34a", "Moderate": "#d97706", "High": "#dc2626", "Critical": "#7c3aed"}
RISK_BG = {"Low": "#f0fdf4", "Moderate": "#fffbeb", "High": "#fef2f2", "Critical": "#f5f3ff"}


def risk_badge(level: str) -> str:
    color = RISK_COLORS.get(level, "#64748b")
    background = RISK_BG.get(level, "#f8fafc")
    return (
        f'<span style="background:{background};color:{color};padding:4px 14px;'
        f'border-radius:20px;font-weight:700;font-size:1rem;">{level}</span>'
    )


summary = get_summary()
cases = get_cases()
forecast = get_forecast(forecast_period="4w")
risk = get_risk()

st.title("Outbreak Dashboard")
st.caption("Real-time Lassa Fever surveillance - Nigeria")

if not summary:
    st.warning("No data yet. Check that FastAPI is running and CSV_DATA_PATH points to a valid local CSV.")
    st.stop()

current_risk = "Unknown"
if risk:
    avg_score = sum(row.get("risk_score", 0) for row in risk) / len(risk)
    if avg_score >= 76:
        current_risk = "Critical"
    elif avg_score >= 51:
        current_risk = "High"
    elif avg_score >= 26:
        current_risk = "Moderate"
    else:
        current_risk = "Low"

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Epi Week", f"W{summary.get('epi_week', '-')} / {summary.get('year', '-')}")
col2.metric("Confirmed Cases", summary.get("total_confirmed", 0))
col3.metric("Suspected Cases", summary.get("total_suspected", 0))
col4.metric("Deaths", summary.get("total_deaths", 0))
col5.metric("States Affected", summary.get("states_affected", 0))

st.markdown("---")

col_r, col_f = st.columns([1, 2])
with col_r:
    st.subheader("Current Risk Level")
    st.markdown(risk_badge(current_risk), unsafe_allow_html=True)
    st.caption("Based on latest 4-week forecast average across all states")

with col_f:
    if forecast:
        df_f = pd.DataFrame(forecast)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=[f"W{row['target_epi_week']}/{row['target_year']}" for row in forecast],
            y=[row["predicted_cases"] for row in forecast],
            mode="lines+markers",
            name="Predicted",
            line=dict(color="#2563eb", width=2),
        ))
        if "upper_bound" in df_f.columns:
            fig.add_trace(go.Scatter(
                x=[f"W{row['target_epi_week']}/{row['target_year']}" for row in forecast] * 2,
                y=[row["upper_bound"] for row in forecast] + [row["lower_bound"] for row in forecast][::-1],
                fill="toself",
                fillcolor="rgba(37,99,235,0.1)",
                line=dict(color="rgba(255,255,255,0)"),
                name="80% CI",
            ))
        fig.update_layout(
            title="4-Week National Forecast",
            xaxis_title="Epi Week",
            yaxis_title="Predicted Confirmed Cases",
            plot_bgcolor="white",
            paper_bgcolor="white",
            height=240,
            margin=dict(t=40, b=30, l=40, r=20),
            legend=dict(orientation="h", y=-0.25),
        )
        st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

st.subheader("National Historical Trend")
if cases:
    df = pd.DataFrame(cases)
    national = (
        df.groupby(["year", "epi_week"])["confirmed_cases"]
        .sum()
        .reset_index()
        .sort_values(["year", "epi_week"])
    )
    national["label"] = national.apply(lambda row: f"W{row.epi_week}/{row.year}", axis=1)

    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        x=national["label"],
        y=national["confirmed_cases"],
        marker_color="#3b82f6",
        name="Confirmed",
    ))
    fig2.update_layout(
        xaxis_title="Epi Week",
        yaxis_title="Confirmed Cases",
        plot_bgcolor="white",
        paper_bgcolor="white",
        height=320,
        margin=dict(t=20, b=40, l=40, r=20),
    )
    st.plotly_chart(fig2, use_container_width=True)
else:
    st.info("No historical data available yet.")

st.subheader("Top Affected States - Latest Week")
if cases:
    df_latest = df[
        (df["year"] == summary.get("year")) &
        (df["epi_week"] == summary.get("epi_week"))
    ].sort_values("confirmed_cases", ascending=False).head(10)
    if not df_latest.empty:
        st.dataframe(
            df_latest[["state", "confirmed_cases", "suspected_cases", "deaths", "cfr"]]
            .rename(columns={
                "state": "State",
                "confirmed_cases": "Confirmed",
                "suspected_cases": "Suspected",
                "deaths": "Deaths",
                "cfr": "CFR %",
            }),
            use_container_width=True,
            hide_index=True,
        )
