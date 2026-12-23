"""Export the fitted Titanic pipeline (impute/encode + random forest) to plain JSON for the browser."""

import json
from pathlib import Path

import numpy as np
from sklearn.pipeline import Pipeline

from .data import CATEGORICAL, NUMERIC


def _floor32(thr: np.ndarray) -> np.ndarray:
    """Largest float32 <= threshold. Trees compare float32 inputs, so `x <= t` is unchanged
    and the value round-trips through 9 significant digits."""
    t32 = thr.astype(np.float32)
    return np.where(t32.astype(np.float64) > thr, np.nextafter(t32, np.float32(-np.inf)), t32)


def export_model(model: Pipeline, path: Path) -> None:
    """Only RandomForest pipelines are supported; raises otherwise so a silent mismatch can't ship."""
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    if not hasattr(clf, "estimators_"):
        raise ValueError("browser export supports RandomForestClassifier only")
    num_imp = prep.named_transformers_["num"].named_steps["simpleimputer"]
    cat_pipe = prep.named_transformers_["cat"]
    cat_imp, ohe = cat_pipe.named_steps["simpleimputer"], cat_pipe.named_steps["onehotencoder"]
    trees = []
    for est in clf.estimators_:
        t = est.tree_
        leaf = t.children_left == -1
        v = t.value[:, 0, :]
        p = np.where(leaf, v[:, 1] / v.sum(axis=1), 0.0)
        trees.append(
            {
                "l": t.children_left.tolist(),
                "r": t.children_right.tolist(),
                "f": np.where(leaf, -1, t.feature).tolist(),
                "t": [float(f"{v:.9g}") for v in _floor32(np.where(leaf, 0.0, t.threshold))],
                "p": np.round(p, 5).tolist(),
            }
        )
    spec = {
        "type": "forest",
        "numeric": NUMERIC,
        "numeric_fill": num_imp.statistics_.tolist(),
        "categorical": {c: [str(x) for x in cats] for c, cats in zip(CATEGORICAL, ohe.categories_)},
        "categorical_fill": [str(x) for x in cat_imp.statistics_],
        "trees": trees,
    }
    path.write_text(json.dumps(spec, separators=(",", ":")))
