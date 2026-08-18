"""Forecast generation from the active CSV dataset."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from backend.training.features import DRY_SEASON_WEEKS
from backend.utils.csv_loader import load_outbreak_data
from backend.utils.logger import logger


MODEL_DIR = Path("./datasets/models")

FORECAST_HORIZONS = {
    "1w": 1,
    "4w": 4,
    "12w": 12,
}

# Risk thresholds are percentages of the historical maximum.
RISK_THRESHOLDS = [
    (75, "Critical"),
    (50, "High"),
    (25, "Moderate"),
    (0, "Low"),
]

_FORECAST_CACHE: dict[tuple[str, str], list["ForecastPoint"]] = {}

DEFAULT_FEATURE_COLS = [
    "state_encoded",
    "week_of_year",
    "month",
    "quarter",
    "dry_season",
    "cases_lag_1",
    "cases_lag_2",
    "cases_lag_4",
    "cases_lag_8",
    "rolling_mean_4",
    "rolling_mean_8",
    "rolling_std_4",
    "temperature",
    "humidity",
    "rainfall",
    "soil_moisture",
    "ndvi",
]


@dataclass
class ForecastPoint:
    target_epi_week: int
    target_year: int
    state: Optional[str]
    is_national: bool
    predicted_cases: float
    lower_bound: float
    upper_bound: float
    risk_score: float
    risk_level: str
    model_name: str
    forecast_period: str


def _advance_week(week: int, year: int) -> tuple[int, int]:
    """
    Advance one epidemiological week.

    The dataset currently uses a 52-week epidemiological year.
    """
    if week >= 52:
        return 1, year + 1

    return week + 1, year


def _get_weekly_max_cases(
    df: pd.DataFrame,
    epi_week: int,
) -> float:
    """
    Get the historical maximum confirmed cases for a specific
    epidemiological week.

    The dataframe passed to this function determines the scope:

    - State dataframe -> state-specific historical maximum.
    - National dataframe -> national historical maximum.

    This avoids using a hardcoded global maximum.
    """
    if df.empty:
        return 0.0

    historical = df[df["epi_week"] == epi_week]

    if historical.empty:
        return 0.0

    return float(historical["confirmed_cases"].max())


def _risk_score(
    cases: float,
    max_cases: float,
) -> tuple[float, str]:
    """
    Calculate risk as a percentage of the historical maximum.

    Example:
        predicted cases = 100
        historical max = 200

        risk score = (100 / 200) * 100 = 50%

    Risk levels are then determined from RISK_THRESHOLDS.
    """
    if max_cases <= 0:
        return 0.0, "Low"

    score = min(100.0, (cases / max_cases) * 100)

    for threshold, level in RISK_THRESHOLDS:
        if score >= threshold:
            return round(score, 1), level

    return round(score, 1), "Low"


def _load_model(name: str):
    """Load a trained model from disk."""
    path = MODEL_DIR / f"{name}.pkl"

    if not path.exists():
        raise FileNotFoundError(
            f"Model not found: {path}. Using moving-average fallback."
        )

    with open(path, "rb") as fh:
        return pickle.load(fh)


def _prepare_features(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Prepare the active outbreak dataset for forecasting."""

    prepared = (
        df.copy()
        .sort_values(["state", "year", "epi_week"])
        .reset_index(drop=True)
    )

    prepared["state_encoded"] = pd.Categorical(
        prepared["state"]
    ).codes

    prepared["week_of_year"] = prepared["epi_week"].astype(int)

    for col in DEFAULT_FEATURE_COLS:
        if col not in prepared.columns:
            prepared[col] = 0

        prepared[col] = pd.to_numeric(
            prepared[col],
            errors="coerce",
        ).fillna(0)

    return prepared, DEFAULT_FEATURE_COLS


def _national_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a national-level dataframe by aggregating state-level
    outbreak records by epidemiological week.
    """

    numeric_cols = [
        col
        for col in DEFAULT_FEATURE_COLS
        if col in df.columns and col != "state_encoded"
    ]

    national = (
        df.groupby(
            ["year", "epi_week"],
            as_index=False,
        )
        .agg(
            {
                "confirmed_cases": "sum",
                **{
                    col: "mean"
                    for col in numeric_cols
                },
            }
        )
        .sort_values(
            ["year", "epi_week"]
        )
        .reset_index(drop=True)
    )

    national["state"] = "National"

    # National state encoding is not used as a real state identifier,
    # but we retain the column because it is part of the model features.
    national["state_encoded"] = df["state_encoded"].mean()

    return national


def _seed_for_group(
    group: pd.DataFrame,
    feature_cols: list[str],
    state: str | None,
) -> pd.Series:
    """Create the initial forecasting row for a state or national group."""

    ordered = group.sort_values(
        ["year", "epi_week"]
    )

    last = ordered.iloc[-1]

    seed = pd.Series(
        {
            col: float(last.get(col, 0))
            for col in feature_cols
        }
    )

    seed["confirmed_cases"] = float(
        last["confirmed_cases"]
    )

    seed["_history"] = list(
        ordered["confirmed_cases"].tail(8)
    )

    seed["_start_week"] = int(
        last["epi_week"]
    )

    seed["_start_year"] = int(
        last["year"]
    )

    seed["_state"] = state

    return seed


def _forecast_series(
    model,
    model_name: str,
    seed_row: pd.Series,
    feature_cols: list[str],
    historical_df: pd.DataFrame,
    steps: int,
    start_week: int,
    start_year: int,
    state: str | None,
    forecast_period: str,
) -> list[ForecastPoint]:
    """
    Generate a forecast series.

    historical_df is used specifically to determine the historical
    maximum cases for each target epidemiological week. For state
    forecasts it contains that state's historical data. For national
    forecasts it contains national aggregated data.
    """

    results: list[ForecastPoint] = []

    current = seed_row.copy()

    week = start_week
    year = start_year

    history: list[float] = list(
        current.get(
            "_history",
            [current.get("confirmed_cases", 0)],
        )
    )

    for _ in range(steps):

        # Move to the next epidemiological week.
        week, year = _advance_week(
            week,
            year,
        )

        # ---------------------------------------------------------
        # Lag features
        # ---------------------------------------------------------
        for lag in [1, 2, 4, 8]:
            current[f"cases_lag_{lag}"] = (
                history[-lag]
                if len(history) >= lag
                else 0.0
            )

        # ---------------------------------------------------------
        # Rolling features
        # ---------------------------------------------------------
        recent = history[-8:]

        current["rolling_mean_4"] = (
            float(np.mean(recent[-4:]))
            if recent
            else 0.0
        )

        current["rolling_mean_8"] = (
            float(np.mean(recent))
            if recent
            else 0.0
        )

        current["rolling_std_4"] = (
            float(np.std(recent[-4:]))
            if len(recent) >= 2
            else 0.0
        )

        # ---------------------------------------------------------
        # Temporal features
        # ---------------------------------------------------------
        current["week_of_year"] = week

        current["month"] = min(
            12,
            max(
                1,
                (week - 1) // 4 + 1,
            ),
        )

        current["quarter"] = (
            current["month"] - 1
        ) // 3 + 1

        current["dry_season"] = int(
            week in DRY_SEASON_WEEKS
        )

        # ---------------------------------------------------------
        # Generate prediction
        # ---------------------------------------------------------
        if model is None:
            pred = (
                float(np.mean(history[-4:]))
                if history
                else 0.0
            )

        else:
            X = np.array(
                [
                    [
                        current.get(col, 0)
                        for col in feature_cols
                    ]
                ]
            )

            pred = float(
                np.clip(
                    model.predict(X)[0],
                    0,
                    None,
                )
            )

        # ---------------------------------------------------------
        # Prediction interval
        # ---------------------------------------------------------
        # Lightweight interval proxy so forecast generation remains fast.
        noise = max(
            float(current["rolling_std_4"]),
            pred * 0.15,
        )

        lower = max(
            0.0,
            pred - noise,
        )

        upper = pred + noise

        # ---------------------------------------------------------
        # Historical maximum for this target week
        # ---------------------------------------------------------
        max_cases = _get_weekly_max_cases(
            historical_df,
            epi_week=week,
        )

        # ---------------------------------------------------------
        # Risk score
        # ---------------------------------------------------------
        risk_score, risk_level = _risk_score(
            cases=pred,
            max_cases=max_cases,
        )

        # ---------------------------------------------------------
        # Store forecast point
        # ---------------------------------------------------------
        results.append(
            ForecastPoint(
                target_epi_week=week,
                target_year=year,
                state=state,
                is_national=(state is None),
                predicted_cases=round(
                    pred,
                    2,
                ),
                lower_bound=round(
                    lower,
                    2,
                ),
                upper_bound=round(
                    upper,
                    2,
                ),
                risk_score=risk_score,
                risk_level=risk_level,
                model_name=model_name,
                forecast_period=forecast_period,
            )
        )

        # Add prediction to history so that subsequent forecast
        # steps can use it for lag and rolling features.
        history.append(pred)

    return results


def generate_forecasts(
    model_names: list[str] | None = None,
    forecast_periods: list[str] | None = None,
) -> list[ForecastPoint]:
    """
    Generate forecasts from the active CSV without writing to a database.
    """

    if model_names is None:
        model_names = [
            "random_forest",
            "xgboost",
        ]

    if forecast_periods is None:
        forecast_periods = list(
            FORECAST_HORIZONS
        )

    # -------------------------------------------------------------
    # Load outbreak data
    # -------------------------------------------------------------
    raw = load_outbreak_data()

    if raw.empty:
        raise ValueError(
            "No outbreak data available in the configured CSV."
        )

    # -------------------------------------------------------------
    # Prepare features
    # -------------------------------------------------------------
    df, feature_cols = _prepare_features(
        raw
    )

    # -------------------------------------------------------------
    # Create national-level dataframe
    # -------------------------------------------------------------
    national_df = _national_frame(
        df
    )

    # -------------------------------------------------------------
    # Create forecasting groups
    #
    # Each tuple contains:
    #   state name
    #   forecast dataframe
    #   historical dataframe used for risk calculation
    #
    # For national forecasts:
    #   forecast dataframe = national_df
    #   historical dataframe = national_df
    #
    # For state forecasts:
    #   forecast dataframe = state group
    #   historical dataframe = same state group
    # -------------------------------------------------------------
    groups: list[
        tuple[
            str | None,
            pd.DataFrame,
            pd.DataFrame,
        ]
    ] = [
        (
            None,
            national_df,
            national_df,
        )
    ]

    for state, group in df.groupby("state"):
        groups.append(
            (
                state,
                group,
                group,
            )
        )

    # -------------------------------------------------------------
    # Generate forecasts
    # -------------------------------------------------------------
    all_forecasts: list[ForecastPoint] = []

    for model_name in model_names:

        try:
            model = _load_model(
                model_name
            )

        except FileNotFoundError as exc:
            logger.warning(
                str(exc)
            )
            model = None

        for (
            state,
            group,
            historical_df,
        ) in groups:

            seed = _seed_for_group(
                group,
                feature_cols,
                state,
            )

            for period in forecast_periods:

                steps = FORECAST_HORIZONS.get(
                    period
                )

                if steps is None:
                    raise ValueError(
                        f"Unsupported forecast period: {period}"
                    )

                all_forecasts.extend(
                    _forecast_series(
                        model=model,
                        model_name=model_name,
                        seed_row=seed,
                        feature_cols=feature_cols,
                        historical_df=historical_df,
                        steps=steps,
                        start_week=int(
                            seed["_start_week"]
                        ),
                        start_year=int(
                            seed["_start_year"]
                        ),
                        state=state,
                        forecast_period=period,
                    )
                )

    logger.info(
        f"Generated {len(all_forecasts)} forecast points"
    )

    return all_forecasts


def refresh_forecast_cache(
    model_names: list[str] | None = None,
    forecast_periods: list[str] | None = None,
) -> list[ForecastPoint]:
    """Generate and store forecasts in memory for fast API responses."""

    rows = generate_forecasts(
        model_names=model_names,
        forecast_periods=forecast_periods,
    )

    for row in rows:
        _FORECAST_CACHE.setdefault(
            (
                row.model_name,
                row.forecast_period,
            ),
            [],
        )

    for key in {
        (
            row.model_name,
            row.forecast_period,
        )
        for row in rows
    }:
        _FORECAST_CACHE[key] = [
            row
            for row in rows
            if (
                row.model_name,
                row.forecast_period,
            )
            == key
        ]

    return rows


def get_cached_forecasts(
    model_name: str | None = None,
    forecast_period: str | None = None,
) -> list[ForecastPoint]:
    """
    Return cached forecasts, generating the requested model/period
    on demand.
    """

    if model_name and forecast_period:

        key = (
            model_name,
            forecast_period,
        )

        if key not in _FORECAST_CACHE:
            refresh_forecast_cache(
                model_names=[model_name],
                forecast_periods=[forecast_period],
            )

        return _FORECAST_CACHE.get(
            key,
            [],
        )

    if not _FORECAST_CACHE:
        refresh_forecast_cache(
            model_names=["random_forest"],
            forecast_periods=["4w"],
        )

    rows = [
        row
        for cached in _FORECAST_CACHE.values()
        for row in cached
    ]

    if model_name:
        rows = [
            row
            for row in rows
            if row.model_name == model_name
        ]

    if forecast_period:
        rows = [
            row
            for row in rows
            if row.forecast_period == forecast_period
        ]

    return rows