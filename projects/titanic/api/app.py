"""Titanic JSON API (metrics + prediction), mounted by the hub under /api/titanic."""

import json

import joblib
import pandas as pd
from fastapi import APIRouter, HTTPException

from .. import METRICS_PATH, MODEL_PATH
from ..data import FEATURES, add_features
from .schemas import Passenger, Prediction

router = APIRouter()


def _require_artifacts() -> None:
    if not (MODEL_PATH.exists() and METRICS_PATH.exists()):
        raise HTTPException(503, "Artifacts missing: run `make train-titanic` first.")


@router.get("/metrics")
def metrics() -> dict:
    _require_artifacts()
    return json.loads(METRICS_PATH.read_text())


@router.post("/predict")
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
