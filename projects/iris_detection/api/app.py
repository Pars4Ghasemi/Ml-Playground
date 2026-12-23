"""FastAPI dashboard for the Iris model.

Run from the repo root:  uv run uvicorn iris_detection.api.app:app --app-dir projects --reload
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .. import METRICS_PATH, MODEL_PATH
from .schemas import Measurements, Prediction

STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Iris model dashboard")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def _load() -> tuple[dict, dict]:
    if not (MODEL_PATH.exists() and METRICS_PATH.exists()):
        raise HTTPException(503, "Artifacts missing: run `make train` first.")
    return joblib.load(MODEL_PATH), json.loads(METRICS_PATH.read_text())


@app.get("/")
def dashboard() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/metrics")
def metrics() -> dict:
    return _load()[1]


@app.post("/api/predict")
def predict(m: Measurements) -> Prediction:
    bundle, _ = _load()
    row = pd.DataFrame(
        [[m.sepal_length, m.sepal_width, m.petal_length, m.petal_width]],
        columns=list(bundle["model"].feature_names_in_),
    )
    proba = bundle["model"].predict_proba(row)[0]
    classes = bundle["class_names"]
    return Prediction(
        prediction=classes[int(proba.argmax())],
        probabilities={c: float(p) for c, p in zip(classes, proba)},
    )
