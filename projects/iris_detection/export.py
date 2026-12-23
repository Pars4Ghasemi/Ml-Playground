"""Export the fitted Iris pipeline (StandardScaler + LogisticRegression) to plain JSON.

The browser dashboard runs inference from this file, so it also works on static hosting.
"""

import json
from pathlib import Path

from sklearn.pipeline import Pipeline


def export_model(
    model: Pipeline, feature_names: list[str], class_names: list[str], path: Path
) -> None:
    scaler, clf = model[0], model[-1]
    if not hasattr(clf, "coef_"):
        raise ValueError("browser export supports the logistic-regression pipeline only")
    spec = {
        "type": "softmax_linear",
        "features": feature_names,
        "classes": class_names,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": clf.coef_.tolist(),
        "intercept": clf.intercept_.tolist(),
    }
    path.write_text(json.dumps(spec, separators=(",", ":")))
