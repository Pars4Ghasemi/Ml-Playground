"""Titanic survival classifier (Hugging Face dataset): training pipeline and FastAPI dashboard."""

from pathlib import Path

ARTIFACT_DIR = Path(__file__).parent / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
MODEL_JSON_PATH = ARTIFACT_DIR / "model.json"
