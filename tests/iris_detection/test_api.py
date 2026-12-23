import pytest
from fastapi.testclient import TestClient
from hub.app import app
from iris_detection import MODEL_PATH

FIELDS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


@pytest.fixture(scope="module")
def client() -> TestClient:
    if not MODEL_PATH.exists():
        pytest.skip("run `make train` first")
    return TestClient(app)


def test_metrics(client):
    m = client.get("/api/iris_detection/metrics").json()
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
    r = client.post("/api/iris_detection/predict", json=dict(zip(FIELDS, row))).json()
    assert r["prediction"] == label
    assert abs(sum(r["probabilities"].values()) - 1) < 1e-6


def test_predict_rejects_bad_input(client):
    assert client.post("/api/iris_detection/predict", json={"sepal_length": -1}).status_code == 422
