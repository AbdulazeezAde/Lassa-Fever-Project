"""Map data preparation for geographic visualizations."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

GEO_CSV_PATH = Path("datasets/raw/nigerian_states.csv")
RISK_LEVELS = {
    "Low": {"min": 0, "max": 25, "color": "#10B981"},
    "Moderate": {"min": 25, "max": 50, "color": "#FBBF24"},
    "High": {"min": 50, "max": 75, "color": "#F97316"},
    "Critical": {"min": 75, "max": 100, "color": "#DC2626"},
}


@lru_cache(maxsize=1)
def load_states_geolocation(geo_csv: str | Path = GEO_CSV_PATH) -> pd.DataFrame:
    """Load Nigerian state centroids and regional metadata."""
    path = Path(geo_csv)
    if not path.exists():
        raise FileNotFoundError(f"State geolocation file not found: {path}")
    geo_df = pd.read_csv(path)
    required = {"state", "latitude", "longitude", "region"}
    missing = required - set(geo_df.columns)
    if missing:
        raise ValueError(f"Geolocation CSV is missing columns: {', '.join(sorted(missing))}")
    return geo_df


def enrich_outbreak_data_with_coords(df_outbreak: pd.DataFrame) -> pd.DataFrame:
    """Ensure outbreak rows include latitude, longitude, and region.

    Real training data may already include coordinates. The lookup file is used
    only to fill missing coordinates and add region labels.
    """
    geo_df = load_states_geolocation()
    merged = df_outbreak.merge(geo_df, on="state", how="left", suffixes=("", "_lookup"))
    if "latitude" not in merged.columns:
        merged["latitude"] = merged["latitude_lookup"]
    else:
        merged["latitude"] = merged["latitude"].fillna(merged["latitude_lookup"])
    if "longitude" not in merged.columns:
        merged["longitude"] = merged["longitude_lookup"]
    else:
        merged["longitude"] = merged["longitude"].fillna(merged["longitude_lookup"])
    return merged.drop(columns=["latitude_lookup", "longitude_lookup"], errors="ignore")


def _categorise_risk(score: float) -> str:
    if score < 25:
        return "Low"
    if score < 50:
        return "Moderate"
    if score < 75:
        return "High"
    return "Critical"


def compute_current_risk_map(
    df: pd.DataFrame,
    latest_week: int | None = None,
    latest_year: int | None = None,
) -> pd.DataFrame:
    """Compute current risk by state for map rendering."""
    if df.empty:
        return pd.DataFrame(columns=[
            "state", "latitude", "longitude", "region", "confirmed_cases",
            "deaths", "cfr", "risk_score", "risk_level",
        ])

    if latest_week is None or latest_year is None:
        latest = df.sort_values(["year", "epi_week"]).iloc[-1]
        latest_year = int(latest["year"])
        latest_week = int(latest["epi_week"])

    current = df[(df["epi_week"] == latest_week) & (df["year"] == latest_year)].copy()
    risk_data = enrich_outbreak_data_with_coords(current)
    risk_data["risk_score"] = (risk_data["confirmed_cases"] / 300 * 100).clip(0, 100).round(1)
    risk_data["risk_level"] = risk_data["risk_score"].apply(_categorise_risk)

    output_cols = [
        "state", "latitude", "longitude", "region", "confirmed_cases",
        "deaths", "cfr", "risk_score", "risk_level",
    ]
    return risk_data[output_cols].sort_values("risk_score", ascending=False).reset_index(drop=True)


def compute_state_time_series(df: pd.DataFrame, state: str) -> dict:
    """Return geographic metadata and historical case series for one state."""
    state_data = df[df["state"].str.lower() == state.lower()].sort_values(["year", "epi_week"])
    if state_data.empty:
        raise ValueError(f"No outbreak data found for state: {state}")

    geo_df = load_states_geolocation()
    geo_match = geo_df[geo_df["state"].str.lower() == state.lower()]
    if geo_match.empty:
        raise ValueError(f"No geolocation found for state: {state}")
    coords = geo_match.iloc[0]

    return {
        "state": str(coords["state"]),
        "latitude": float(coords["latitude"]),
        "longitude": float(coords["longitude"]),
        "region": str(coords["region"]),
        "series": state_data[[col for col in ["year", "epi_week", "week_start_date", "week_end_date", "confirmed_cases", "deaths", "cfr"] if col in state_data.columns]].to_dict("records"),
    }

