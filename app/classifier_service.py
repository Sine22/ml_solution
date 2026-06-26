from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool

from app.classifier import BotProbabilityClassifier, classifier_from_environment
from app.schemas import PredictRequest, PredictResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    classifier = classifier_from_environment()
    await run_in_threadpool(classifier.load)
    app.state.classifier = classifier
    yield


app = FastAPI(
    title="youare.bot classifier service",
    description="Internal bot-probability classifier loaded from MLflow.",
    version="3.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "classifier",
        "health": "/health",
        "predict": "/predict",
    }


@app.get("/health")
def health() -> dict[str, Any]:
    classifier: BotProbabilityClassifier = app.state.classifier
    return {
        "status": "ok",
        "source": classifier.source,
        "model_name": classifier.model_name,
        "model_loaded": classifier.is_loaded,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    classifier: BotProbabilityClassifier = app.state.classifier
    probability = classifier.predict_bot_probability(request.text)
    return PredictResponse(
        id=uuid4(),
        message_id=request.id,
        dialog_id=request.dialog_id,
        participant_index=request.participant_index,
        is_bot_probability=probability,
    )
