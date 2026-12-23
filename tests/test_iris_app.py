import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

APP = Path(__file__).parent.parent / "iris database" / "app.py"


@pytest.fixture(scope="module")
def client() -> TestClient:
    if not (APP.parent / "model.joblib").exists():
        pytest.skip("run iris_training.ipynb first")
    spec = importlib.util.spec_from_file_location("iris_app", APP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return TestClient(mod.app)


def test_dashboard_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "Iris model dashboard" in r.text


def test_metrics(client):
    m = client.get("/api/metrics").json()
    assert m["test"]["accuracy"] > m["test"]["baseline_accuracy"]
    assert len(m["confusion_matrix"]) == 3


@pytest.mark.parametrize(
    "row,label",
    [
        ((5.1, 3.5, 1.4, 0.2), "setosa"),
        ((6.0, 2.9, 4.5, 1.5), "versicolor"),
        ((6.8, 3.0, 5.5, 2.1), "virginica"),
    ],
)
def test_predict(client, row, label):
    body = dict(
        zip(["sepal_length", "sepal_width", "petal_length", "petal_width"], row)
    )
    r = client.post("/api/predict", json=body).json()
    assert r["prediction"] == label
    assert abs(sum(r["probabilities"].values()) - 1) < 1e-6


def test_predict_rejects_bad_input(client):
    assert client.post("/api/predict", json={"sepal_length": -1}).status_code == 422
