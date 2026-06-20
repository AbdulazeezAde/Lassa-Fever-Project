"""CSV-backed epidemiological case endpoints."""

from fastapi import APIRouter, Query

from backend.utils.csv_loader import load_outbreak_data

router = APIRouter()


@router.get("/")
def get_cases(
    state: str | None = Query(None),
    year: int | None = Query(None),
    epi_week: int | None = Query(None),
):
    df = load_outbreak_data()
    if state:
        df = df[df["state"].str.lower() == state.lower()]
    if year:
        df = df[df["year"] == year]
    if epi_week:
        df = df[df["epi_week"] == epi_week]

    return df[
        ["year", "epi_week", "state", "confirmed_cases", "suspected_cases", "deaths", "cfr"]
    ].to_dict(orient="records")


@router.get("/summary")
def get_summary():
    """National totals for the most recent epi-week in the CSV."""
    df = load_outbreak_data()
    if df.empty:
        return {}
    latest = df.sort_values(["year", "epi_week"]).iloc[-1]
    rows = df[(df["year"] == latest["year"]) & (df["epi_week"] == latest["epi_week"])]
    return {
        "year": int(latest["year"]),
        "epi_week": int(latest["epi_week"]),
        "total_confirmed": int(rows["confirmed_cases"].sum()),
        "total_suspected": int(rows["suspected_cases"].sum()),
        "total_deaths": int(rows["deaths"].sum()),
        "states_affected": int((rows["confirmed_cases"] > 0).sum()),
    }
