import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from hub import STATIC_DIR, build
from hub.app import app
from hub.registry import PROJECTS
from iris_detection.data import load_data as load_iris
from titanic.data import FEATURES, add_features, load_raw
from titanic.train import MODEL_PATH as TITANIC_MODEL

PARITY = Path(__file__).parent / "parity.mjs"
node = shutil.which("node")
client = TestClient(app)


def test_dashboard_served():
    r = client.get("/")
    assert r.status_code == 200 and "Mini ML/DL projects" in r.text
    assert client.get("/app.js").status_code == 200


@pytest.mark.parametrize("p", PROJECTS, ids=lambda p: p.id)
def test_data_files(p):
    assert client.get(f"/data/{p.id}/metrics.json").json()["test"]["accuracy"] > 0.7
    assert client.get(f"/data/{p.id}/model.json").json()["type"]
    assert client.get(f"/data/{p.id}/secret.json").status_code == 404
    assert client.get("/data/nope/metrics.json").status_code == 404


def test_static_build(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "SITE_DIR", tmp_path / "site")
    build.build()
    site = tmp_path / "site"
    assert (site / "index.html").exists() and (site / ".nojekyll").exists()
    for p in PROJECTS:
        assert (site / "data" / p.id / "model.json").exists()


def _run_parity(model_json, cases, tmp_path):
    f = tmp_path / "cases.json"
    f.write_text(json.dumps(cases))
    out = subprocess.run(
        [node, str(PARITY), str(model_json), str(f), str(STATIC_DIR / "inference.js")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(out)


@pytest.mark.skipif(node is None, reason="node not installed")
@pytest.mark.skipif(not TITANIC_MODEL.exists(), reason="train first")
def test_browser_inference_matches_sklearn_iris(tmp_path):
    import joblib
    from iris_detection import MODEL_PATH

    bundle = joblib.load(MODEL_PATH)
    X, _, _ = load_iris()
    proba = bundle["model"].predict_proba(X)
    names = bundle["feature_names"]
    cases = [
        {"input": dict(zip(names, map(float, row))), "expected": p.tolist()}
        for row, p in zip(X.to_numpy(), proba)
    ]
    from iris_detection import MODEL_JSON_PATH

    res = _run_parity(MODEL_JSON_PATH, cases, tmp_path)
    assert res["n"] == 150 and res["worst"] < 1e-9


@pytest.mark.skipif(node is None, reason="node not installed")
@pytest.mark.skipif(not TITANIC_MODEL.exists(), reason="train first")
def test_browser_inference_matches_sklearn_titanic(tmp_path):
    import joblib
    import pandas as pd
    from titanic import MODEL_JSON_PATH

    df = add_features(load_raw())
    model = joblib.load(TITANIC_MODEL)["model"]
    proba = model.predict_proba(df[FEATURES])[:, 1]

    def clean(v):
        return None if pd.isna(v) else v

    cases = [
        {
            "input": {
                "Pclass": r.Pclass,
                "Sex": clean(r.Sex),
                "Embarked": clean(r.Embarked),
                "Age": clean(r.Age),
                "Fare": float(r.Fare),
                "SibSp": int(r.SibSp),
                "Parch": int(r.Parch),
            },
            "expected": [float(p)],
        }
        for r, p in zip(df.itertuples(), proba)
    ]
    res = _run_parity(MODEL_JSON_PATH, cases, tmp_path)
    assert res["n"] == 891 and res["worst"] < 1e-4
