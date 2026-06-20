"""Risk endpoints derived from cached CSV-backed forecasts."""

from fastapi import APIRouter

from backend.services.predictor import get_cached_forecasts

router = APIRouter()


@router.get("/")
def get_risk():
    """Latest 4-week risk level per state."""
    forecast_rows = [
        row for row in get_cached_forecasts(model_name="random_forest", forecast_period="4w")
        if not row.is_national and row.target_epi_week
    ]
    latest_by_state = {}
    for row in forecast_rows:
        latest_by_state[row.state] = row

    return [
        {
            "state": r.state,
            "risk_score": r.risk_score,
            "risk_level": r.risk_level,
            "predicted_cases": r.predicted_cases,
            "model_name": r.model_name,
        }
        for r in latest_by_state.values()
    ]
