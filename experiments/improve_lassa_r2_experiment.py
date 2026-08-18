from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier, XGBRegressor


CSV_PATH = Path("datasets/raw/lassa_fever_data.csv")
OUT_PATH = Path("datasets/processed/improved_r2_experiment_metrics.json")

OLD_METRICS = {
    "random_forest_original_all_records": {
        "mae": 1.0525,
        "rmse": 6.9868,
        "r2": -1.2963,
        "mape": 218.5601,
    },
    "xgboost_original_all_records": {
        "mae": 1.8089,
        "rmse": 7.0294,
        "r2": -1.3244,
        "mape": 241.4281,
    },
    "linear_regression_original_all_records": {
        "mae": 2.2459,
        "rmse": 6.5124,
        "r2": -0.9951,
        "mape": 157.5198,
    },
}

FILTERED_80_20_METRICS = {
    "random_forest_filtered_80_20": {
        "mae": 9.0577,
        "rmse": 14.9976,
        "r2": 0.0901,
        "mape": 302.0191,
    },
    "xgboost_filtered_80_20": {
        "mae": 8.1260,
        "rmse": 12.9643,
        "r2": 0.3201,
        "mape": 258.0846,
    },
    "linear_regression_filtered_80_20": {
        "mae": 14.3978,
        "rmse": 28.9012,
        "r2": -2.3789,
        "mape": 547.9983,
    },
}


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true > 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    pred = np.clip(y_pred, 0, None)
    return {
        "mae": round(float(mean_absolute_error(y_true, pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, pred))), 4),
        "r2": round(float(r2_score(y_true, pred)), 4),
        "mape": round(mape(y_true, pred), 4),
    }


def load_and_validate() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    df["state"] = df["state"].astype(str).str.strip()
    numeric_cols = [
        "year",
        "epi_week",
        "confirmed_cases",
        "suspected_cases",
        "deaths",
        "cfr",
        "temperature",
        "humidity",
        "rainfall",
        "soil_moisture",
        "ndvi",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["year", "epi_week", "state", "confirmed_cases"]).copy()
    df["year"] = df["year"].astype(int)
    df["epi_week"] = df["epi_week"].astype(int)
    for col in ["confirmed_cases", "suspected_cases", "deaths", "cfr"]:
        df[col] = df[col].fillna(0).clip(lower=0)
    return df.sort_values(["state", "year", "epi_week"]).reset_index(drop=True)


def build_expanded_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    feat = df.copy()
    dry_weeks = set(range(1, 18)) | set(range(44, 53))
    feat["month"] = ((feat["epi_week"] - 1) // 4 + 1).clip(1, 12).astype(int)
    feat["quarter"] = ((feat["month"] - 1) // 3 + 1).astype(int)
    feat["week_of_year"] = feat["epi_week"].astype(int)
    feat["dry_season"] = feat["epi_week"].isin(dry_weeks).astype(int)
    feat["state_encoded"] = LabelEncoder().fit_transform(feat["state"])

    signal_cols = ["confirmed_cases", "suspected_cases", "deaths", "cfr"]
    lag_steps = [1, 2, 4, 8, 12, 26, 52]
    rolling_windows = [4, 8, 12]
    engineered_cols: list[str] = []

    for col in signal_cols:
        by_state = feat.groupby("state")[col]
        for lag in lag_steps:
            out_col = f"{col}_lag_{lag}"
            feat[out_col] = by_state.shift(lag)
            engineered_cols.append(out_col)
        for window in rolling_windows:
            mean_col = f"{col}_rolling_mean_{window}"
            sum_col = f"{col}_rolling_sum_{window}"
            feat[mean_col] = by_state.transform(
                lambda x: x.shift(1).rolling(window, min_periods=1).mean()
            )
            feat[sum_col] = by_state.transform(
                lambda x: x.shift(1).rolling(window, min_periods=1).sum()
            )
            engineered_cols.extend([mean_col, sum_col])

    feat["confirmed_growth_rate"] = (
        (feat["confirmed_cases_lag_1"] - feat["confirmed_cases_lag_4"])
        / (feat["confirmed_cases_lag_4"].abs() + 1)
    )
    feat["suspected_to_confirmed_lag1"] = (
        feat["suspected_cases_lag_1"] / (feat["confirmed_cases_lag_1"].abs() + 1)
    )
    engineered_cols.extend(["confirmed_growth_rate", "suspected_to_confirmed_lag1"])

    climate_cols = ["temperature", "humidity", "rainfall", "soil_moisture", "ndvi"]
    for col in climate_cols:
        feat[col] = feat.groupby("state")[col].transform(lambda x: x.fillna(x.median()))
        feat[col] = feat[col].fillna(feat[col].median())

    feature_cols = [
        "state_encoded",
        "week_of_year",
        "month",
        "quarter",
        "dry_season",
    ] + engineered_cols + climate_cols
    feat = feat.dropna(subset=feature_cols).reset_index(drop=True)
    return feat, feature_cols


def tune_xgb(train: pd.DataFrame, val: pd.DataFrame, feature_cols: list[str]) -> dict:
    grid = {
        "max_depth": [2, 3, 4],
        "learning_rate": [0.03, 0.05],
        "n_estimators": [300, 600],
        "min_child_weight": [1, 3],
        "subsample": [0.9],
        "colsample_bytree": [0.9],
        "reg_lambda": [1.0, 5.0],
    }
    best_score = float("inf")
    best_params = None
    X_train = train[feature_cols].values
    y_train = np.log1p(train["confirmed_cases"].values)
    X_val = val[feature_cols].values
    y_val = val["confirmed_cases"].values

    keys = list(grid)
    for values in product(*(grid[key] for key in keys)):
        params = dict(zip(keys, values))
        model = XGBRegressor(
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
            **params,
        )
        model.fit(X_train, y_train)
        pred = np.expm1(model.predict(X_val))
        score = mean_squared_error(y_val, np.clip(pred, 0, None))
        if score < best_score:
            best_score = score
            best_params = params
    assert best_params is not None
    return best_params


def train_log_regressor(model, train: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str]) -> dict:
    model.fit(train[feature_cols].values, np.log1p(train["confirmed_cases"].values))
    pred = np.expm1(model.predict(test[feature_cols].values))
    return metrics(test["confirmed_cases"].values, pred)


def train_capped_xgb(
    params: dict,
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    quantile: float = 0.99,
) -> dict:
    cap = float(train["confirmed_cases"].quantile(quantile))
    y_train = np.minimum(train["confirmed_cases"].values, cap)
    model = XGBRegressor(objective="reg:squarederror", random_state=42, n_jobs=-1, **params)
    model.fit(train[feature_cols].values, np.log1p(y_train))
    pred = np.expm1(model.predict(test[feature_cols].values))
    return {**metrics(test["confirmed_cases"].values, pred), "target_cap": round(cap, 4)}


def train_two_stage_xgb(params: dict, train: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str]) -> dict:
    X_train = train[feature_cols].values
    X_test = test[feature_cols].values
    y_event = (train["confirmed_cases"].values > 0).astype(int)
    classifier = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    classifier.fit(X_train, y_event)

    positive_train = train.loc[train["confirmed_cases"] > 0].copy()
    regressor = XGBRegressor(objective="reg:squarederror", random_state=42, n_jobs=-1, **params)
    regressor.fit(positive_train[feature_cols].values, np.log1p(positive_train["confirmed_cases"].values))

    event_pred = classifier.predict(X_test)
    count_pred = np.expm1(regressor.predict(X_test))
    final_pred = np.where(event_pred == 1, count_pred, 0)
    return metrics(test["confirmed_cases"].values, final_pred)


def main() -> None:
    raw = load_and_validate()
    feat, feature_cols = build_expanded_features(raw)
    zero_cols = ["confirmed_cases", "suspected_cases", "deaths", "cfr"]
    all_four_zero = (feat[zero_cols] == 0).all(axis=1)
    filtered = feat.loc[~all_four_zero].copy()

    tune_train = filtered.loc[filtered["year"] <= 2023].copy()
    val = filtered.loc[filtered["year"] == 2024].copy()
    final_train = filtered.loc[filtered["year"] <= 2024].copy()
    test = filtered.loc[filtered["year"] >= 2025].copy()

    best_params = tune_xgb(tune_train, val, feature_cols)

    experiments = {
        **OLD_METRICS,
        **FILTERED_80_20_METRICS,
        "random_forest_filtered_year_holdout_log_expanded": train_log_regressor(
            RandomForestRegressor(n_estimators=500, max_depth=10, random_state=42, n_jobs=-1),
            final_train,
            test,
            feature_cols,
        ),
        "linear_regression_filtered_year_holdout_log_expanded": train_log_regressor(
            LinearRegression(),
            final_train,
            test,
            feature_cols,
        ),
        "xgboost_filtered_year_holdout_log_expanded_tuned": train_log_regressor(
            XGBRegressor(objective="reg:squarederror", random_state=42, n_jobs=-1, **best_params),
            final_train,
            test,
            feature_cols,
        ),
        "xgboost_filtered_year_holdout_log_expanded_tuned_cap99": train_capped_xgb(
            best_params,
            final_train,
            test,
            feature_cols,
        ),
        "two_stage_xgboost_filtered_year_holdout_log_expanded_tuned": train_two_stage_xgb(
            best_params,
            final_train,
            test,
            feature_cols,
        ),
    }

    payload = {
        "notes": [
            "Original metrics are the saved all-record model metrics from datasets/models/metrics.json.",
            "Filtered 80:20 metrics are the previous non-empty outbreak-row experiment.",
            "Improved experiments remove rows only when confirmed_cases, suspected_cases, deaths, and cfr are all zero.",
            "Improved experiments use expanded outbreak lag/rolling features, log1p target training, and a year-based holdout.",
            "XGBoost tuning used <=2023 for tuning training, 2024 for validation, and 2025-2026 for final testing.",
        ],
        "data": {
            "validated_rows": int(len(raw)),
            "expanded_feature_rows_before_filter": int(len(feat)),
            "removed_all_four_zero_rows_after_feature_building": int(all_four_zero.sum()),
            "filtered_feature_rows": int(len(filtered)),
            "tuning_train_rows_le_2023": int(len(tune_train)),
            "validation_rows_2024": int(len(val)),
            "final_train_rows_le_2024": int(len(final_train)),
            "test_rows_2025_2026": int(len(test)),
            "feature_count": int(len(feature_cols)),
        },
        "best_xgboost_params": best_params,
        "metrics": experiments,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
