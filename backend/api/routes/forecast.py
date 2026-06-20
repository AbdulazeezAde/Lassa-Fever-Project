"""Forecast endpoints generated from the active CSV dataset."""

from dataclasses import asdict

from fastapi import APIRouter, HTTPException

from backend.services.predictor import get_cached_forecasts, refresh_forecast_cache

router = APIRouter()


@router.get("/")
def get_forecast(
    model_name: str = "random_forest",
    forecast_period: str = "4w",
    state: str | None = None,
):
    try:
        rows = get_cached_forecasts(model_name=model_name, forecast_period=forecast_period)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if state:
        rows = [row for row in rows if row.state and row.state.lower() == state.lower()]
    else:
        rows = [row for row in rows if row.is_national]

    return [asdict(row) for row in rows]


@router.post("/predict")
def trigger_prediction():
    """Refresh forecasts immediately from the active CSV and loaded model artifacts."""
    forecasts = refresh_forecast_cache()
    return {"status": "prediction_complete", "forecasts": [asdict(row) for row in forecasts]}
