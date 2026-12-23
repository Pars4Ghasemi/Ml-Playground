import pytest
from fastapi.testclient import TestClient
from titanic import MODEL_PATH
from titanic.api.app import app

BASE = {
    "pclass": 1,
    "sex": "female",
    "age": 30,
    "sibsp": 0,
    "parch": 0,
    "fare": 80,
    "embarked": "C",
}


@pytest.fixture(scope="module")
def client() -> TestClient:
    if not MODEL_PATH.exists():
        pytest.skip("run `make train-titanic` first")
    return TestClient(app)


def test_dashboard_and_static(client):
    assert "Titanic model dashboard" in client.get("/").text
    assert client.get("/static/dashboard.js").status_code == 200


def test_metrics(client):
    m = client.get("/api/metrics").json()
    assert m["test"]["accuracy"] > m["test"]["baseline_accuracy"]


def test_predict_ordering(client):
    rich_woman = client.post("/api/predict", json=BASE).json()
    poor_man = client.post(
        "/api/predict", json={**BASE, "pclass": 3, "sex": "male", "fare": 7.5, "embarked": "S"}
    ).json()
    assert 0 <= poor_man["probability"] <= 1
    assert rich_woman["probability"] > poor_man["probability"]
    assert rich_woman["survived"] is True and poor_man["survived"] is False


@pytest.mark.parametrize("bad", [{"pclass": 4}, {"sex": "x"}, {"age": -1}, {"embarked": "Z"}])
def test_predict_rejects_bad_input(client, bad):
    assert client.post("/api/predict", json={**BASE, **bad}).status_code == 422
