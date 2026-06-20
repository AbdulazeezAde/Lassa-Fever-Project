"""Forecast page — predicted cases with CI, all horizons, model toggle."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from frontend.components.api_client import get_forecast, get_cases, trigger_prediction

st.title("📈 Outbreak Forecast")
st.caption("Short, medium, and long-term predictions with confidence intervals")

# ── Controls ───────────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns([1,1,2])
with col1:
    model = st.selectbox("Model", ["random_forest", "xgboost", "baseline_lr"],
                         format_func=lambda x: {"random_forest":"Random Forest",
                                                 "xgboost":"XGBoost",
                                                 "baseline_lr":"Baseline LR"}[x])
with col2:
    period = st.selectbox("Horizon", ["1w","4w","12w"],
                          index=1,
                          format_func=lambda x: {"1w":"1 Week","4w":"4 Weeks","12w":"12 Weeks"}[x])
with col3:
    if st.button("🔄 Refresh Forecast", type="primary"):
        result = trigger_prediction()
        st.success("Forecast generation queued. Refresh in ~30 seconds.")
        st.cache_data.clear()

# ── Fetch data ─────────────────────────────────────────────────────────────────
forecast = get_forecast(model_name=model, forecast_period=period)
history  = get_cases()

if not forecast:
    st.warning("No forecast data available. Click **Refresh Forecast** above.")
    st.stop()

df_f = pd.DataFrame(forecast)
df_f["label"] = df_f.apply(lambda r: f"W{r.target_epi_week}/{r.target_year}", axis=1)
df_f = df_f.sort_values(["target_year","target_epi_week"])

# ── Main forecast chart ────────────────────────────────────────────────────────
fig = go.Figure()

# Historical line
if history:
    df_h = pd.DataFrame(history)
    nat = (df_h.groupby(["year","epi_week"])["confirmed_cases"]
           .sum().reset_index()
           .sort_values(["year","epi_week"])
           .tail(26))
    nat["label"] = nat.apply(lambda r: f"W{r.epi_week}/{r.year}", axis=1)
    fig.add_trace(go.Scatter(
        x=nat["label"], y=nat["confirmed_cases"],
        mode="lines+markers", name="Historical",
        line=dict(color="#64748b", width=2, dash="dot"),
        marker=dict(size=5),
    ))

# CI band
if "upper_bound" in df_f.columns:
    fig.add_trace(go.Scatter(
        x=list(df_f["label"]) + list(df_f["label"])[::-1],
        y=list(df_f["upper_bound"]) + list(df_f["lower_bound"])[::-1],
        fill="toself", fillcolor="rgba(37,99,235,0.12)",
        line=dict(color="rgba(0,0,0,0)"), name="80% CI",
        showlegend=True,
    ))

# Forecast line
fig.add_trace(go.Scatter(
    x=df_f["label"], y=df_f["predicted_cases"],
    mode="lines+markers+text", name="Forecast",
    line=dict(color="#2563eb", width=3),
    marker=dict(size=8),
    text=df_f["predicted_cases"].round(0).astype(int).astype(str),
    textposition="top center",
))

fig.update_layout(
    title=f"Lassa Fever Forecast — Next {period.replace('w',' Week(s)')} [{model.replace('_',' ').title()}]",
    xaxis_title="Epi Week",
    yaxis_title="Predicted Confirmed Cases",
    plot_bgcolor="white", paper_bgcolor="white",
    height=440,
    legend=dict(orientation="h", y=-0.2),
    margin=dict(t=50, b=60, l=50, r=30),
    hovermode="x unified",
)
st.plotly_chart(fig, use_container_width=True)

# ── Risk level timeline ────────────────────────────────────────────────────────
st.subheader("Risk Level by Week")
RISK_NUM = {"Low": 1, "Moderate": 2, "High": 3, "Critical": 4}
RISK_COL = {"Low": "#16a34a", "Moderate": "#d97706", "High": "#dc2626", "Critical": "#7c3aed"}

if "risk_level" in df_f.columns:
    df_f["risk_num"] = df_f["risk_level"].map(RISK_NUM)
    fig2 = go.Figure()
    for lvl, num in RISK_NUM.items():
        sub = df_f[df_f["risk_level"] == lvl]
        if sub.empty: continue
        fig2.add_trace(go.Bar(
            x=sub["label"], y=sub["risk_num"],
            marker_color=RISK_COL[lvl], name=lvl,
        ))
    fig2.update_layout(
        barmode="overlay",
        yaxis=dict(tickvals=[1,2,3,4], ticktext=["Low","Moderate","High","Critical"]),
        plot_bgcolor="white", paper_bgcolor="white",
        height=240, margin=dict(t=20, b=40, l=80, r=20),
        legend=dict(orientation="h", y=-0.35),
    )
    st.plotly_chart(fig2, use_container_width=True)

# ── Forecast table ─────────────────────────────────────────────────────────────
st.subheader("Forecast Data Table")
display_cols = ["label","predicted_cases","lower_bound","upper_bound","risk_level","risk_score"]
available = [c for c in display_cols if c in df_f.columns]
st.dataframe(
    df_f[available].rename(columns={
        "label":"Week","predicted_cases":"Predicted",
        "lower_bound":"Lower (80%CI)","upper_bound":"Upper (80%CI)",
        "risk_level":"Risk Level","risk_score":"Risk Score",
    }),
    use_container_width=True, hide_index=True,
)

# ── Export ─────────────────────────────────────────────────────────────────────
csv = df_f[available].to_csv(index=False)
st.download_button("⬇️ Download Forecast CSV", csv, "forecast.csv", "text/csv")
