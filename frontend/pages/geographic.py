"""Geographic page - interactive Nigerian risk maps and state trends."""

import os
import sys

import folium
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from frontend.components.api_client import get_cases, get_map_risk, get_state_time_series

st.title("Geographic Risk Analysis")
st.caption("Interactive Nigerian state risk hotspots and case trends")

risk_response = get_map_risk()
risk_rows = risk_response.get("data", [])
legend = risk_response.get("legend", {})

if not risk_rows:
    st.warning("No map data available. Confirm the backend is running and the CSV has state rows.")
    st.stop()

df_risk = pd.DataFrame(risk_rows)

view = st.tabs(["Risk Hotspots", "State Trends", "Case Clusters"])


def _risk_color(level: str) -> str:
    return legend.get(level, {}).get("color", "#64748B")


with view[0]:
    left, right = st.columns([1, 2])
    with left:
        st.subheader("Current Risk")
        min_cases = st.slider("Minimum confirmed cases", 0, int(df_risk["confirmed_cases"].max()), 0)
        levels = st.multiselect(
            "Risk levels",
            ["Low", "Moderate", "High", "Critical"],
            default=["Low", "Moderate", "High", "Critical"],
        )
        filtered = df_risk[
            (df_risk["confirmed_cases"] >= min_cases) &
            (df_risk["risk_level"].isin(levels))
        ].copy()

        st.metric("States Shown", len(filtered))
        st.metric("Highest Risk Score", f"{filtered['risk_score'].max():.1f}" if not filtered.empty else "0")

    with right:
        nigeria_map = folium.Map(location=[9.1, 8.7], zoom_start=6, tiles="CartoDB positron")
        for row in filtered.to_dict("records"):
            if pd.isna(row.get("latitude")) or pd.isna(row.get("longitude")):
                continue
            radius = max(float(row["confirmed_cases"]) * 450, 5000)
            color = _risk_color(row["risk_level"])
            folium.Circle(
                location=[row["latitude"], row["longitude"]],
                radius=radius,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.65,
                popup=folium.Popup(
                    f"<b>{row['state']}</b> ({row['region']})<br>"
                    f"Confirmed: {row['confirmed_cases']:.0f}<br>"
                    f"Deaths: {row['deaths']:.0f}<br>"
                    f"CFR: {row['cfr']:.2f}%<br>"
                    f"Risk: {row['risk_level']} ({row['risk_score']:.1f})",
                    max_width=260,
                ),
                tooltip=f"{row['state']}: {row['risk_level']}",
            ).add_to(nigeria_map)
        st_folium(nigeria_map, width=None, height=560)

    st.subheader("Risk Table")
    table = filtered.sort_values("risk_score", ascending=False)[
        ["state", "region", "confirmed_cases", "deaths", "cfr", "risk_score", "risk_level"]
    ]
    st.dataframe(table, use_container_width=True, hide_index=True)

with view[1]:
    states = sorted(df_risk["state"].dropna().unique().tolist())
    selected_state = st.selectbox("State", states, index=states.index("Edo") if "Edo" in states else 0)
    state_payload = get_state_time_series(selected_state)
    series = state_payload.get("series", [])

    if series:
        df_series = pd.DataFrame(series)
        df_series["label"] = df_series.apply(lambda row: f"W{int(row.epi_week)}/{int(row.year)}", axis=1)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Confirmed", int(df_series["confirmed_cases"].sum()))
        c2.metric("Total Deaths", int(df_series["deaths"].sum()))
        c3.metric("Latest CFR", f"{df_series['cfr'].iloc[-1]:.2f}%")

        fig = px.line(
            df_series,
            x="label",
            y=["confirmed_cases", "deaths"],
            labels={"value": "Count", "label": "Epi Week", "variable": "Metric"},
            title=f"{selected_state} Case Trend",
        )
        fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", height=420)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No time-series data found for the selected state.")

with view[2]:
    cases = get_cases()
    if cases:
        df_cases = pd.DataFrame(cases)
        by_state = df_cases.groupby("state", as_index=False)["confirmed_cases"].sum()
        cluster_df = by_state.merge(df_risk[["state", "region", "latitude", "longitude"]], on="state", how="left")
        fig = px.scatter_mapbox(
            cluster_df,
            lat="latitude",
            lon="longitude",
            size="confirmed_cases",
            color="region",
            hover_name="state",
            hover_data={"confirmed_cases": True, "latitude": False, "longitude": False},
            zoom=5,
            center={"lat": 9.1, "lon": 8.7},
            height=560,
            title="Cumulative Case Clusters by State",
        )
        fig.update_layout(mapbox_style="open-street-map", margin=dict(t=45, b=0, l=0, r=0))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No case data available for cluster analysis.")
