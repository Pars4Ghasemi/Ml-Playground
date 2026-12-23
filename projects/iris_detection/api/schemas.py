from pydantic import BaseModel, Field


class Measurements(BaseModel):
    sepal_length: float = Field(gt=0, le=20, description="cm")
    sepal_width: float = Field(gt=0, le=20, description="cm")
    petal_length: float = Field(gt=0, le=20, description="cm")
    petal_width: float = Field(gt=0, le=20, description="cm")


class Prediction(BaseModel):
    prediction: str
    probabilities: dict[str, float]
