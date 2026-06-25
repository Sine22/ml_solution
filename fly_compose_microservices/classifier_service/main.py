from __future__ import annotations

import math
import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


class PredictResponse(BaseModel):
    label: str
    is_bot_probability: float = Field(ge=0.0, le=1.0)
    model_name: str
    model_version: str


class KeywordClassifier:
    bot_keywords = {
        "as an ai": 2.0,
        "language model": 1.8,
        "assistant": 0.9,
        "i can help": 0.8,
        "structured": 0.6,
        "step-by-step": 0.6,
        "automated": 0.7,
        "generate": 0.6,
        "certainly": 0.4,
        "overall": 0.3,
        "however": 0.3,
    }

    human_keywords = {
        "lol": -0.6,
        "haha": -0.5,
        "idk": -0.7,
        "gonna": -0.4,
        "wanna": -0.4,
    }

    def predict_probability(self, text: str) -> float:
        normalized = text.casefold()
        logit = _logit(0.12)
        logit += min(len(normalized) / 700.0, 1.0) * 0.35

        for keyword, weight in self.bot_keywords.items():
            if keyword in normalized:
                logit += weight

        for keyword, weight in self.human_keywords.items():
            if keyword in normalized:
                logit += weight

        probability = 1.0 / (1.0 + math.exp(-logit))
        return round(max(0.0, min(1.0, probability)), 4)


def _logit(probability: float) -> float:
    probability = max(0.0001, min(0.9999, probability))
    return math.log(probability / (1.0 - probability))


@asynccontextmanager
async def lifespan(app_: FastAPI):
    app_.state.model = KeywordClassifier()
    app_.state.model_name = os.getenv("MODEL_NAME", "keyword-bot-classifier")
    app_.state.model_version = os.getenv("MODEL_VERSION", "v1")
    yield
    app_.state.model = None


app = FastAPI(
    title="ML Solution Classifier",
    description="Internal keyword-based bot probability classifier.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready", tags=["system"])
def ready() -> dict[str, Any]:
    return {
        "status": "ready",
        "model_name": app.state.model_name,
        "model_version": app.state.model_version,
    }


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
def predict(request: PredictRequest) -> PredictResponse:
    probability = app.state.model.predict_probability(request.text)
    label = "bot" if probability >= 0.5 else "human"
    return PredictResponse(
        label=label,
        is_bot_probability=probability,
        model_name=app.state.model_name,
        model_version=app.state.model_version,
    )

