import pytest
from titanic.data import FEATURES, add_features, load_raw, split_data
from titanic.train import candidates, cv_scores, select_best


@pytest.fixture(scope="module")
def data():
    raw = add_features(load_raw())
    return raw[FEATURES], raw["Survived"]


def test_split_stratified_and_disjoint(data):
    X, y = data
    X_tr, X_te, y_tr, y_te = split_data(X, y)
    assert len(X_tr) + len(X_te) == 891
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert abs(y_tr.mean() - y_te.mean()) < 0.02


def test_features_have_no_target_leak(data):
    X, _ = data
    assert "Survived" not in X.columns and "PassengerId" not in X.columns


def test_best_model_beats_baseline_in_cv(data):
    X, y = data
    X_tr, _, y_tr, _ = split_data(X, y)
    cv = cv_scores(candidates(), X_tr, y_tr)
    best = select_best(cv)
    assert cv[best]["roc_auc"] > 0.8
    assert cv[best]["accuracy"] > cv["baseline_majority"]["accuracy"] + 0.1
