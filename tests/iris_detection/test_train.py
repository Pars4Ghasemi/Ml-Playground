from iris_detection.data import load_data, split_data
from iris_detection.train import candidates, cross_validate, select_best


def test_split_is_stratified_and_disjoint():
    X, y, _ = load_data()
    X_tr, X_te, _, y_te = split_data(X, y)
    assert len(X_tr) == 120 and len(X_te) == 30
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert y_te.value_counts().nunique() == 1  # 10 per class


def test_models_beat_baseline_in_cv():
    X, y, _ = load_data()
    X_tr, _, y_tr, _ = split_data(X, y)
    cv = cross_validate(candidates(), X_tr, y_tr)
    best = select_best(cv)
    assert not best.startswith("baseline")
    assert cv[best]["mean"] > cv["baseline_majority"]["mean"] + 0.4
