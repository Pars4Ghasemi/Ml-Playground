"""FastAPI dashboard for the Titanic model (served from the repo root: make serve-titanic)."""

import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .. import METRICS_PATH, MODEL_PATH
from ..data import FEATURES, add_features
from .schemas import Passenger, Prediction

STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Titanic model dashboard")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def _require_artifacts() -> None:
    if not (MODEL_PATH.exists() and METRICS_PATH.exists()):
        raise HTTPException(503, "Artifacts missing: run `make train-titanic` first.")


@app.get("/")
def dashboard() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/metrics")
def metrics() -> dict:
    _require_artifacts()
    return json.loads(METRICS_PATH.read_text())


@app.post("/api/predict")
def predict(p: Passenger) -> Prediction:
    _require_artifacts()
    model = joblib.load(MODEL_PATH)["model"]
    row = pd.DataFrame(
        [
            {
                "Pclass": p.pclass,
                "Sex": p.sex,
                "Age": p.age,
                "SibSp": p.sibsp,
                "Parch": p.parch,
                "Fare": p.fare,
                "Embarked": p.embarked,
            }
        ]
    )
    proba = float(model.predict_proba(add_features(row)[FEATURES])[0, 1])
    return Prediction(survived=proba >= 0.5, probability=proba)
