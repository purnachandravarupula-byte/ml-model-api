from __future__ import annotations

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """One sample: a value for every feature, keyed by feature name (see GET /model)."""

    features: dict[str, float] = Field(
        ...,
        examples=[{"mean radius": 14.1, "mean texture": 19.3, "...": 0.0}],
    )


class BatchPredictRequest(BaseModel):
    samples: list[PredictRequest] = Field(..., min_length=1, max_length=1000)


class Prediction(BaseModel):
    label: str
    probability: float = Field(..., ge=0, le=1, description="Probability of the predicted label")
    probabilities: dict[str, float]


class BatchPredictResponse(BaseModel):
    predictions: list[Prediction]


class ModelInfo(BaseModel):
    version: str
    classes: list[str]
    features: list[str]
    metrics: dict[str, float | int]


class Health(BaseModel):
    status: str
    model_loaded: bool
