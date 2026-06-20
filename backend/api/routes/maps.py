"""Geographic map data endpoints."""

from datetime import datetime

from fastapi import APIRouter, HTTPException, Query

from backend.utils.csv_loader import load_outbreak_data
from backend.utils.map_data import (
    RISK_LEVELS,
    compute_current_risk_map,
    compute_state_time_series,
    load_states_geolocation,
)

router = APIRouter()


@router.get("/risk-choropleth")
def get_risk_choropleth(
    year: int | None = Query(None),
    epi_week: int | None = Query(None),
):
    """Return current risk data per state for choropleth and marker maps."""
    try:
        df = load_outbreak_data()
        risk_data = compute_current_risk_map(df, latest_week=epi_week, latest_year=year)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "data": risk_data.to_dict("records"),
        "timestamp": datetime.utcnow().isoformat(),
        "legend": RISK_LEVELS,
    }


@router.get("/time-series-by-state")
def get_time_series_map(state: str = Query(...)):
    """Return case counts over time for a single state."""
    try:
        return compute_state_time_series(load_outbreak_data(), state)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/states")
def get_states_geolocation():
    """Return Nigerian state centroids and regions."""
    try:
        return {"data": load_states_geolocation().to_dict("records")}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
