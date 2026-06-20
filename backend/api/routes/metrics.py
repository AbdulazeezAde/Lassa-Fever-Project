"""backend/api/routes/metrics.py"""
from fastapi import APIRouter
from backend.training.train import load_metrics

router = APIRouter()

@router.get("/")
def get_metrics():
    return load_metrics()
