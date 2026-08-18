# Lassa Fever Outbreak Prediction System

Lassa Fever surveillance and forecasting for Nigeria. Data now flows through a single CSV file, which keeps the project smaller, faster, and easier to deploy.

## What Runs

- FastAPI backend
- React dashboard
- CSV-based case data loading
- Offline model training from CSV
- Forecast and risk endpoints generated from the active dataset

## Data File

Default path:

```bash
datasets/raw/lassa_fever_data.csv
```

Configure another path with:

```bash
CSV_DATA_PATH=./datasets/raw/lassa_fever_data.csv
```

Required CSV columns:

```text
year, epi_week, state, confirmed_cases, suspected_cases, deaths, cfr,
temperature, humidity, rainfall, soil_moisture, ndvi, month, quarter,
dry_season, season, cases_lag_1, cases_lag_2, cases_lag_4, cases_lag_8,
rolling_mean_4, rolling_mean_8, rolling_std_4
```

A small test dataset is available at:

```bash
datasets/raw/lassa_fever_sample.csv
```

## Local Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Run the backend:

```bash
uvicorn backend.main:app --reload
```

Run the dashboard:

```bash
cd frontend
npm install
npm run dev
```

Services:

| Service | URL |
| --- | --- |
| Backend API | http://localhost:8000 |
| API docs | http://localhost:8000/docs |
| Frontend | http://localhost:5173 |

## Docker

```bash
docker compose up --build
```

The Docker setup runs only two services:

- `backend`
- `frontend` React/Vite dashboard

The CSV and model artifact directories are mounted into the backend container.

## API

| Endpoint | Description |
| --- | --- |
| `GET /health` | Service health |
| `POST /auth/register` | Register an in-memory user |
| `POST /auth/token` | Issue JWT |
| `GET /auth/me` | Current user |
| `GET /cases/` | Filter case rows from CSV |
| `GET /cases/summary` | Latest national totals |
| `POST /cases/upload` | Validate and replace active CSV |
| `GET /forecast/` | Generate forecast from CSV |
| `POST /forecast/predict` | Generate all forecast horizons |
| `GET /risk/` | Latest state risk levels |
| `GET /metrics/` | Saved model metrics |

## Data Upload Workflow

1. Open the React dashboard.
2. Go to **Upload Data**.
3. Choose a CSV with the required columns.
4. The page validates the file and previews the first rows.
5. Click **Upload CSV** to replace the active dataset.
6. Dashboard pages reload from the new CSV.

The backend caches the CSV in memory and clears that cache after upload.

## Training

Train models offline from the active CSV:

```bash
python -c "from backend.training.train import run_training; run_training()"
```

Artifacts are written to:

```text
datasets/models/
datasets/processed/
```
