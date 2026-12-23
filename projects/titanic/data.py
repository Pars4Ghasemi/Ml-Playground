"""Load the Titanic dataset from the Hugging Face Hub and split it (before any fitting)."""

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

SEED = 42
HF_DATASET = "phihung/titanic"
NUMERIC = ["Age", "Fare", "SibSp", "Parch", "FamilySize"]
CATEGORICAL = ["Pclass", "Sex", "Embarked"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "Survived"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise feature engineering only (no statistics learned from data)."""
    df = df.copy()
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    for col in ("Sex", "Embarked"):  # normalise missing values to NaN for the imputer
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    df["Pclass"] = df["Pclass"].astype(str)
    return df


def load_raw() -> pd.DataFrame:
    """Download (and cache) the dataset; returns the 891-row labelled table."""
    df = load_dataset(HF_DATASET, split="train").to_pandas()
    assert len(df) == 891 and set(df[TARGET].unique()) == {0, 1}
    return df


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    df = add_features(load_raw())
    return df[FEATURES], df[TARGET]


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, seed: int = SEED):
    """Stratified train/test split."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
