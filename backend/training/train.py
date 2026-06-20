"""Offline model training from the configured CSV dataset."""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from backend.training.features import build_features
from backend.utils.csv_loader import load_outbreak_data
from backend.utils.logger import logger

MODEL_DIR = Path("./datasets/models")
METRICS_PATH = Path("./datasets/models/metrics.json")
METRICS_XLSX_PATH = Path("./datasets/processed/model_performance.xlsx")
REQUIRED_MODEL_ARTIFACTS = [
    MODEL_DIR / "random_forest.pkl",
    MODEL_DIR / "xgboost.pkl",
    METRICS_PATH,
]


@dataclass
class ModelMetrics:
    model_name: str
    mae: float
    rmse: float
    r2: float
    mape: float
    trained_at: str
    n_samples: int


def _load_data():
    """Load outbreak and climate features from the configured CSV."""
    df = load_outbreak_data().sort_values(["state", "year", "epi_week"]).reset_index(drop=True)
    logger.info(f"Loaded {len(df)} CSV records for training")
    return df


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true > 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def _compute_metrics(name: str, y_true: np.ndarray, y_pred: np.ndarray, n: int) -> ModelMetrics:
    return ModelMetrics(
        model_name=name,
        mae=round(float(mean_absolute_error(y_true, y_pred)), 4),
        rmse=round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        r2=round(float(r2_score(y_true, y_pred)), 4),
        mape=round(_mape(y_true, y_pred), 4),
        trained_at=datetime.utcnow().isoformat(),
        n_samples=n,
    )


def _train_model(name: str, estimator, X_train, y_train, X_test, y_test) -> tuple:
    logger.info(f"Training {name} ...")
    estimator.fit(X_train, y_train)
    y_pred = np.clip(estimator.predict(X_test), 0, None)
    metrics = _compute_metrics(name, y_test, y_pred, len(y_train))
    logger.info(f"{name}: MAE={metrics.mae}, RMSE={metrics.rmse}, R2={metrics.r2}, MAPE={metrics.mape}%")
    return estimator, metrics


def run_training() -> dict[str, ModelMetrics]:
    """Train models from CSV and persist model artifacts plus metrics."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    raw = _load_data()
    if len(raw) < 50:
        raise ValueError(f"Insufficient training data: only {len(raw)} records. Add more CSV rows before training.")

    df, feature_cols = build_features(raw, fit_encoder=True)
    X = df[feature_cols].values
    y = df["confirmed_cases"].values

    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    logger.info(f"Train={len(X_train)}, Test={len(X_test)}")

    models_to_train = {
        "random_forest": RandomForestRegressor(
            n_estimators=500,
            max_depth=10,
            n_jobs=-1,
            random_state=42,
        ),
        "xgboost": XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
        ),
        "baseline_lr": LinearRegression(),
    }

    all_metrics: dict[str, ModelMetrics] = {}
    for name, estimator in models_to_train.items():
        try:
            trained, metrics = _train_model(name, estimator, X_train, y_train, X_test, y_test)
            with open(MODEL_DIR / f"{name}.pkl", "wb") as fh:
                pickle.dump(trained, fh)
            all_metrics[name] = metrics
        except Exception as exc:
            logger.error(f"Training failed for {name}: {exc}")

    metrics_out = {key: asdict(value) for key, value in all_metrics.items()}
    with open(METRICS_PATH, "w") as fh:
        json.dump(metrics_out, fh, indent=2)
    logger.info(f"Metrics saved to {METRICS_PATH}")
    export_metrics_excel(metrics_out)

    if all_metrics:
        best = min(all_metrics.values(), key=lambda metric: metric.mae)
        logger.info(f"Best model by MAE: {best.model_name} (MAE={best.mae})")

    return all_metrics


def export_metrics_excel(metrics: dict) -> None:
    """Write model performance metrics to an Excel file for offline review."""
    METRICS_XLSX_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for model_name, values in metrics.items():
        row = {"model_name": model_name}
        row.update(values)
        rows.append(row)
    pd.DataFrame(rows).to_excel(METRICS_XLSX_PATH, index=False, sheet_name="model_performance")
    logger.info(f"Model performance Excel saved to {METRICS_XLSX_PATH}")

def model_artifacts_exist() -> bool:
    """Return True when the required trained model artifacts are available."""
    return all(path.exists() and path.stat().st_size > 0 for path in REQUIRED_MODEL_ARTIFACTS)


def train_if_missing() -> bool:
    """Train once when required model artifacts are missing.

    Returns True when training was run, False when existing artifacts were reused.
    """
    missing = [str(path) for path in REQUIRED_MODEL_ARTIFACTS if not path.exists() or path.stat().st_size == 0]
    if not missing:
        if not METRICS_XLSX_PATH.exists() and METRICS_PATH.exists():
            with open(METRICS_PATH) as fh:
                export_metrics_excel(json.load(fh))
        logger.info("Model artifacts found; skipping startup training")
        return False

    logger.warning(f"Missing model artifacts: {missing}. Training models before serving predictions.")
    run_training()
    return True

def load_metrics() -> dict:
    if not METRICS_PATH.exists():
        return {}
    with open(METRICS_PATH) as fh:
        return json.load(fh)


