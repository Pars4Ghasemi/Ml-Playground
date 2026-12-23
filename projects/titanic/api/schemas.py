from typing import Literal

from pydantic import BaseModel, Field


class Passenger(BaseModel):
    pclass: Literal[1, 2, 3]
    sex: Literal["male", "female"]
    age: float = Field(ge=0, le=120)
    sibsp: int = Field(ge=0, le=10)
    parch: int = Field(ge=0, le=10)
    fare: float = Field(ge=0, le=600)
    embarked: Literal["S", "C", "Q"]


class Prediction(BaseModel):
    survived: bool
    probability: float
