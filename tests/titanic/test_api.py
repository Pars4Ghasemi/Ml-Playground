import pytest
from fastapi.testclient import TestClient
from hub.app import app
from titanic import MODEL_PATH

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


def test_metrics(client):
    m = client.get("/api/titanic/metrics").json()
    assert m["test"]["accuracy"] > m["test"]["baseline_accuracy"]


def test_predict_ordering(client):
    rich_woman = client.post("/api/titanic/predict", json=BASE).json()
    poor_man = client.post(
        "/api/titanic/predict",
        json={**BASE, "pclass": 3, "sex": "male", "fare": 7.5, "embarked": "S"},
    ).json()
    assert 0 <= poor_man["probability"] <= 1
    assert rich_woman["probability"] > poor_man["probability"]
    assert rich_woman["survived"] is True and poor_man["survived"] is False


@pytest.mark.parametrize("bad", [{"pclass": 4}, {"sex": "x"}, {"age": -1}, {"embarked": "Z"}])
def test_predict_rejects_bad_input(client, bad):
    assert client.post("/api/titanic/predict", json={**BASE, **bad}).status_code == 422
