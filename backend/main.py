"""FastAPI application entry point."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import auth, cases, forecast, maps, metrics, risk
from backend.utils.config import settings
from backend.services.predictor import refresh_forecast_cache
from backend.training.train import train_if_missing
from backend.utils.csv_loader import load_outbreak_data
from backend.utils.logger import logger

app = FastAPI(
    title="Lassa Fever Outbreak Prediction API",
    version="1.0.0",
    description="CSV-backed Lassa Fever outbreak prediction for Nigeria",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router, prefix="/auth", tags=["Authentication"])
app.include_router(cases.router, prefix="/cases", tags=["Epidemiological Data"])
app.include_router(forecast.router, prefix="/forecast", tags=["Forecasting"])
app.include_router(metrics.router, prefix="/metrics", tags=["Model Metrics"])
app.include_router(risk.router, prefix="/risk", tags=["Risk Assessment"])
app.include_router(maps.router, prefix="/maps", tags=["Maps"])


@app.get("/health", tags=["System"])
def health():
    return {"status": "ok", "env": settings.APP_ENV}


@app.on_event("startup")
async def startup():
    load_outbreak_data()
    if settings.AUTO_TRAIN_ON_STARTUP:
        train_if_missing()
    if settings.AUTO_FORECAST_ON_STARTUP:
        refresh_forecast_cache(model_names=["random_forest"], forecast_periods=["4w"])
    logger.info("Lassa Prediction API started")




