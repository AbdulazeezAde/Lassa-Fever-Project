"""CSV loading and validation for outbreak data."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import HTTPException, UploadFile

from backend.utils.config import settings

REQUIRED_COLUMNS = [
    "year", "epi_week", "state", "confirmed_cases", "suspected_cases", "deaths",
    "cfr", "temperature", "humidity", "rainfall", "soil_moisture", "ndvi",
    "month", "quarter", "dry_season", "season", "cases_lag_1", "cases_lag_2",
    "cases_lag_4", "cases_lag_8", "rolling_mean_4", "rolling_mean_8",
    "rolling_std_4",
]

OPTIONAL_COLUMNS = ["week_start_date", "week_end_date", "latitude", "longitude"]
NUMERIC_COLUMNS = [col for col in REQUIRED_COLUMNS + ["latitude", "longitude"] if col not in {"state", "season", "week_start_date", "week_end_date"}]


def _resolve_csv_path(csv_path: str | None = None) -> Path:
    return Path(csv_path or settings.CSV_DATA_PATH)


def validate_outbreak_data(df: pd.DataFrame) -> pd.DataFrame:
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")

    keep_cols = REQUIRED_COLUMNS + [col for col in OPTIONAL_COLUMNS if col in df.columns]
    cleaned = df[keep_cols].copy()
    cleaned["state"] = cleaned["state"].astype(str).str.strip()
    cleaned["season"] = cleaned["season"].astype(str).str.strip()

    for col in NUMERIC_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    if cleaned[["year", "epi_week", "state"]].isna().any().any():
        raise ValueError("CSV contains empty year, epi_week, or state values")

    cleaned = cleaned.dropna(subset=["confirmed_cases"]).copy()
    cleaned["year"] = cleaned["year"].astype(int)
    cleaned["epi_week"] = cleaned["epi_week"].astype(int)
    cleaned["confirmed_cases"] = cleaned["confirmed_cases"].fillna(0).clip(lower=0)
    cleaned["suspected_cases"] = cleaned["suspected_cases"].fillna(0).clip(lower=0)
    cleaned["deaths"] = cleaned["deaths"].fillna(0).clip(lower=0)
    cleaned["cfr"] = cleaned["cfr"].fillna(0).clip(lower=0)

    for col in ["latitude", "longitude"]:
        if col in cleaned.columns:
            cleaned[col] = cleaned.groupby("state")[col].transform(lambda s: s.fillna(s.median()))
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    return cleaned.sort_values(["year", "epi_week", "state"]).reset_index(drop=True)


@lru_cache(maxsize=4)
def load_outbreak_data(csv_path: str | None = None) -> pd.DataFrame:
    path = _resolve_csv_path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV data file not found: {path}")
    return validate_outbreak_data(pd.read_csv(path))


def clear_data_cache() -> None:
    load_outbreak_data.cache_clear()


async def save_uploaded_csv(file: UploadFile, csv_path: str | None = None) -> dict:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Upload must be a CSV file")

    try:
        df = pd.read_csv(file.file)
        cleaned = validate_outbreak_data(df)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read CSV: {exc}") from exc

    path = _resolve_csv_path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(path, index=False)
    clear_data_cache()
    return {"rows": len(cleaned), "path": str(path)}
