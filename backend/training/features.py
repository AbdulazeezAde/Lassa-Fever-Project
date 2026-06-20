"""
features.py
-----------
Builds the model-ready feature matrix from the merged
outbreak_cases + climate_data dataset.

Feature groups
--------------
Lag features    : cases_lag_1, _2, _4, _8 (weekly)
Rolling stats   : rolling_mean_4, _8, rolling_std_4
Seasonal flags  : month, quarter, week_of_year, dry_season (Nov–Apr)
Climate vars    : temperature, humidity, rainfall, soil_moisture, ndvi
State encoding  : state_encoded (label-encoded int, re-used at predict time)
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from backend.utils.logger import logger

# Weeks 1-17 and 44-52 are Nigeria's dry season (Nov–Apr)
DRY_SEASON_WEEKS = set(range(1, 18)) | set(range(44, 53))

STATE_ENCODER_PATH = Path("./datasets/processed/state_encoder.pkl")
FEATURE_COLS_PATH  = Path("./datasets/processed/feature_cols.pkl")


# ── Public API ─────────────────────────────────────────────────────────────────

def build_features(
    df: pd.DataFrame,
    fit_encoder: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Transform a raw merged dataframe into model-ready features.

    Parameters
    ----------
    df          : merged dataframe with columns:
                  [year, epi_week, state, confirmed_cases,
                   temperature, humidity, rainfall, soil_moisture, ndvi]
    fit_encoder : True during training, False during inference
                  (loads saved LabelEncoder instead of fitting)

    Returns
    -------
    (feature_df, feature_columns)
    """
    df = df.copy()
    df = df.sort_values(["state", "year", "epi_week"]).reset_index(drop=True)

    # ── Date-derived features ──────────────────────────────────────────────────
    df["month"]         = ((df["epi_week"] - 1) // 4 + 1).clip(1, 12).astype(int)
    df["quarter"]       = ((df["month"] - 1) // 3 + 1).astype(int)
    df["week_of_year"]  = df["epi_week"].astype(int)
    df["dry_season"]    = df["epi_week"].isin(DRY_SEASON_WEEKS).astype(int)

    # ── Lag features (per state) ───────────────────────────────────────────────
    for lag in [1, 2, 4, 8]:
        df[f"cases_lag_{lag}"] = (
            df.groupby("state")["confirmed_cases"]
            .shift(lag)
        )

    # ── Rolling features (per state) ──────────────────────────────────────────
    for window in [4, 8]:
        df[f"rolling_mean_{window}"] = (
            df.groupby("state")["confirmed_cases"]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
        )
    df["rolling_std_4"] = (
        df.groupby("state")["confirmed_cases"]
        .transform(lambda x: x.shift(1).rolling(4, min_periods=1).std().fillna(0))
    )

    # ── State encoding ─────────────────────────────────────────────────────────
    if fit_encoder:
        le = LabelEncoder()
        df["state_encoded"] = le.fit_transform(df["state"])
        STATE_ENCODER_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(STATE_ENCODER_PATH, "wb") as fh:
            pickle.dump(le, fh)
    else:
        if not STATE_ENCODER_PATH.exists():
            raise FileNotFoundError(
                f"State encoder not found at {STATE_ENCODER_PATH}. "
                "Run training first."
            )
        with open(STATE_ENCODER_PATH, "rb") as fh:
            le = pickle.load(fh)
        df["state_encoded"] = le.transform(df["state"])

    # ── Climate features — fill NaN with state medians ─────────────────────────
    climate_cols = ["temperature", "humidity", "rainfall", "soil_moisture", "ndvi"]
    for col in climate_cols:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = df.groupby("state")[col].transform(
            lambda x: x.fillna(x.median())
        )
        df[col] = df[col].fillna(df[col].median())   # global fallback

    # ── Assemble feature list ──────────────────────────────────────────────────
    feature_cols = [
        "state_encoded",
        "week_of_year", "month", "quarter", "dry_season",
        "cases_lag_1", "cases_lag_2", "cases_lag_4", "cases_lag_8",
        "rolling_mean_4", "rolling_mean_8", "rolling_std_4",
    ] + climate_cols

    # Drop rows with NaN in any feature (early weeks have no lag data)
    before = len(df)
    df = df.dropna(subset=feature_cols).reset_index(drop=True)
    dropped = before - len(df)
    if dropped:
        logger.debug(f"Feature engineering: dropped {dropped} rows with NaN lags")

    # Persist feature column list for inference
    FEATURE_COLS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(FEATURE_COLS_PATH, "wb") as fh:
        pickle.dump(feature_cols, fh)

    return df, feature_cols


def load_feature_cols() -> list[str]:
    with open(FEATURE_COLS_PATH, "rb") as fh:
        return pickle.load(fh)
