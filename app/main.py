"""FastAPI service for the breast-cancer classifier.

Run locally:  uvicorn app.main:app --reload
Docs:         http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.model import FeatureError, ModelService
from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    Health,
    ModelInfo,
    Prediction,
    PredictRequest,
)

log = logging.getLogger("ml-model-api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.model = ModelService.from_env()
        log.info("model %s loaded", app.state.model.version)
    except FileNotFoundError:
        app.state.model = None
        log.error("no model file found; run `python train.py` first")
    yield


app = FastAPI(
    title="Breast Cancer Classifier API",
    description="A scikit-learn model served with FastAPI. Demo project, not for medical use.",
    version="1.0.0",
    lifespan=lifespan,
)


def _model() -> ModelService:
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run `python train.py`.")
    return model


@app.get("/health", response_model=Health)
def health() -> Health:
    return Health(status="ok", model_loaded=getattr(app.state, "model", None) is not None)


@app.get("/model", response_model=ModelInfo)
def model_info() -> ModelInfo:
    m = _model()
    return ModelInfo(version=m.version, classes=m.classes, features=m.features, metrics=m.metrics)


@app.post("/predict", response_model=Prediction)
def predict(req: PredictRequest) -> Prediction:
    try:
        return Prediction(**_model().predict([req.features])[0])
    except FeatureError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest) -> BatchPredictResponse:
    try:
        preds = _model().predict([s.features for s in req.samples])
    except FeatureError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    return BatchPredictResponse(predictions=[Prediction(**p) for p in preds])
