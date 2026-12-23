"""Iris JSON API (metrics + prediction), mounted by the hub under /api/iris_detection."""

import json

import joblib
import pandas as pd
from fastapi import APIRouter, HTTPException

from .. import METRICS_PATH, MODEL_PATH
from .schemas import Measurements, Prediction

router = APIRouter()


def _load() -> tuple[dict, dict]:
    if not (MODEL_PATH.exists() and METRICS_PATH.exists()):
        raise HTTPException(503, "Artifacts missing: run `make train` first.")
    return joblib.load(MODEL_PATH), json.loads(METRICS_PATH.read_text())


@router.get("/metrics")
def metrics() -> dict:
    return _load()[1]


@router.post("/predict")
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
