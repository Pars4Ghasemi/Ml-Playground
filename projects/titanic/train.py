"""Train, select (CV on train only), evaluate once on test, export artifacts.

Run from the repo root:  make train-titanic
"""

import json
import platform
import random

import joblib
import numpy as np
import sklearn
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import ARTIFACT_DIR, METRICS_PATH, MODEL_JSON_PATH, MODEL_PATH
from .data import (
    CATEGORICAL,
    HF_DATASET,
    NUMERIC,
    SEED,
    add_features,
    load_data,
    load_raw,
    split_data,
)
from .export import export_model


def preprocessor(scale: bool) -> ColumnTransformer:
    """Imputation/encoding live inside the pipeline so they are fit on training folds only."""
    num = [SimpleImputer(strategy="median")] + ([StandardScaler()] if scale else [])
    cat = [SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")]
    return ColumnTransformer(
        [("num", make_pipeline(*num), NUMERIC), ("cat", make_pipeline(*cat), CATEGORICAL)]
    )


def candidates(seed: int = SEED) -> dict[str, BaseEstimator]:
    return {
        "baseline_majority": Pipeline(
            [("prep", preprocessor(False)), ("clf", DummyClassifier(strategy="most_frequent"))]
        ),
        "logistic_regression": Pipeline(
            [("prep", preprocessor(True)), ("clf", LogisticRegression(max_iter=1000))]
        ),
        "random_forest": Pipeline(
            [
                ("prep", preprocessor(False)),
                (
                    "clf",
                    RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=seed),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("prep", preprocessor(False)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_depth=3, learning_rate=0.05, random_state=seed
                    ),
                ),
            ]
        ),
    }


def cv_scores(models: dict, X_train, y_train, seed: int = SEED) -> dict[str, dict[str, float]]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    out = {}
    for name, est in models.items():
        r = cross_validate(est, X_train, y_train, cv=cv, scoring=["accuracy", "roc_auc"])
        out[name] = {
            "accuracy": float(r["test_accuracy"].mean()),
            "accuracy_std": float(r["test_accuracy"].std()),
            "roc_auc": float(r["test_roc_auc"].mean()),
        }
    return out


def select_best(cv: dict) -> str:
    """Best non-baseline model by mean CV ROC AUC (classes are 62/38, so not accuracy alone)."""
    return max((n for n in cv if not n.startswith("baseline")), key=lambda n: cv[n]["roc_auc"])


def train(seed: int = SEED) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    raw = add_features(load_raw())
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y, seed=seed)

    models = candidates(seed)
    cv = cv_scores(models, X_train, y_train, seed)
    best = select_best(cv)
    baseline_acc = accuracy_score(
        y_test, models["baseline_majority"].fit(X_train, y_train).predict(X_test)
    )

    model = models[best].fit(X_train, y_train)
    pred, proba = model.predict(X_test), model.predict_proba(X_test)[:, 1]
    assert np.isfinite(proba).all() and proba.shape == (len(X_test),)
    fpr, tpr, _ = roc_curve(y_test, proba)
    imp = permutation_importance(
        model, X_test, y_test, n_repeats=20, random_state=seed, scoring="roc_auc"
    )
    survival = lambda col: {
        str(k): float(v) for k, v in raw.groupby(col)["Survived"].mean().items()
    }
    metrics = {
        "model": best,
        "dataset": HF_DATASET,
        "seed": seed,
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
        },
        "n_train": len(X_train),
        "n_test": len(X_test),
        "base_rate": float(y.mean()),
        "cv": cv,
        "test": {
            "accuracy": float(accuracy_score(y_test, pred)),
            "f1": float(f1_score(y_test, pred)),
            "roc_auc": float(roc_auc_score(y_test, proba)),
            "baseline_accuracy": float(baseline_acc),
        },
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "roc": {"fpr": fpr.round(4).tolist(), "tpr": tpr.round(4).tolist()},
        "feature_importance": dict(zip(X.columns, map(float, imp.importances_mean))),
        "survival_by_sex": survival("Sex"),
        "survival_by_class": survival("Pclass"),
    }
    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    export_model(model, MODEL_JSON_PATH)
    return metrics


if __name__ == "__main__":
    m = train()
    t = m["test"]
    print(
        f"{m['model']}: acc {t['accuracy']:.3f} auc {t['roc_auc']:.3f} (baseline acc {t['baseline_accuracy']:.3f})"
    )
