"""Data loading and splitting. The split happens before any fitting (no leakage)."""

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

SEED = 42


def load_data() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Return features, integer labels and class names; validates shape and NaNs."""
    iris = load_iris(as_frame=True)
    X, y = iris.data, iris.target
    assert X.shape == (150, 4) and y.shape == (150,)
    assert not X.isna().any().any()
    return X, y, list(iris.target_names)


def split_data(
    X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
