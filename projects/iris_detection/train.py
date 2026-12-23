"""Train, select (CV on train only), evaluate once on test, export artifacts.

Run from the repo root:  uv run python -m iris_detection.train
"""

import json
import platform
import random

import joblib
import numpy as np
import sklearn
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import ARTIFACT_DIR, METRICS_PATH, MODEL_JSON_PATH, MODEL_PATH
from .data import SEED, load_data, split_data
from .export import export_model


def candidates(seed: int = SEED) -> dict[str, BaseEstimator]:
    return {
        "baseline_majority": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=seed),
    }


def cross_validate(models: dict, X_train, y_train, seed: int = SEED) -> dict[str, dict[str, float]]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    out = {}
    for name, est in models.items():
        s = cross_val_score(est, X_train, y_train, cv=cv, scoring="accuracy")
        out[name] = {"mean": float(s.mean()), "std": float(s.std())}
    return out


def select_best(cv_results: dict) -> str:
    """Best non-baseline model by mean CV accuracy."""
    return max(
        (n for n in cv_results if not n.startswith("baseline")), key=lambda n: cv_results[n]["mean"]
    )


def train(seed: int = SEED) -> dict:
    """Full pipeline; writes artifacts and returns the metrics dict."""
    random.seed(seed)
    np.random.seed(seed)
    X, y, class_names = load_data()
    feature_names = [c.replace(" (cm)", "") for c in X.columns]
    X_train, X_test, y_train, y_test = split_data(X, y, seed=seed)

    models = candidates(seed)
    cv_results = cross_validate(models, X_train, y_train, seed)
    best = select_best(cv_results)

    baseline_acc = accuracy_score(
        y_test, models["baseline_majority"].fit(X_train, y_train).predict(X_test)
    )
    model = models[best].fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)
    assert proba.shape == (len(X_test), len(class_names)) and np.isfinite(proba).all()

    clf = model[-1] if hasattr(model, "steps") else model
    imp = np.abs(clf.coef_).mean(axis=0) if hasattr(clf, "coef_") else clf.feature_importances_
    imp = imp / imp.sum()
    report = classification_report(y_test, pred, target_names=class_names, output_dict=True)
    metrics = {
        "model": best,
        "seed": seed,
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
        },
        "n_train": len(X_train),
        "n_test": len(X_test),
        "feature_names": feature_names,
        "class_names": class_names,
        "cv": cv_results,
        "test": {
            "accuracy": float(accuracy_score(y_test, pred)),
            "macro_f1": float(f1_score(y_test, pred, average="macro")),
            "baseline_accuracy": float(baseline_acc),
        },
        "per_class": {
            c: {k: float(report[c][k]) for k in ("precision", "recall", "f1-score", "support")}
            for c in class_names
        },
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "feature_importance": dict(zip(feature_names, map(float, imp))),
        "points": [
            {
                "x": float(X.loc[i, "petal length (cm)"]),
                "y": float(X.loc[i, "petal width (cm)"]),
                "label": class_names[y[i]],
                "split": "test" if i in X_test.index else "train",
            }
            for i in X.index
        ],
    }
    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {"model": model, "feature_names": feature_names, "class_names": class_names}, MODEL_PATH
    )
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    export_model(model, feature_names, class_names, MODEL_JSON_PATH)
    return metrics


if __name__ == "__main__":
    m = train()
    print(
        f"{m['model']}: test accuracy {m['test']['accuracy']:.3f} (baseline {m['test']['baseline_accuracy']:.3f})"
    )
