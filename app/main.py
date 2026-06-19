from __future__ import annotations

import os
import threading
from typing import Dict, List
from uuid import UUID, uuid4

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline


DEFAULT_MODEL_NAME = "Hello-SimpleAI/chatgpt-detector-roberta"


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    dialog_id: UUID
    id: UUID
    participant_index: int = Field(ge=0)


class PredictResponse(BaseModel):
    id: UUID
    message_id: UUID
    dialog_id: UUID
    participant_index: int = Field(ge=0)
    is_bot_probability: float = Field(ge=0.0, le=1.0)


class Classifier:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._pipeline = None
        self._lock = threading.Lock()

    def _load(self):
        if self._pipeline is None:
            with self._lock:
                if self._pipeline is None:
                    tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                    model = AutoModelForSequenceClassification.from_pretrained(
                        self.model_name
                    )
                    self._pipeline = pipeline(
                        "text-classification",
                        model=model,
                        tokenizer=tokenizer,
                        device=-1,
                    )
        return self._pipeline

    def predict_bot_probability(self, text: str) -> float:
        scores: List[Dict[str, float]] = self._load()(
            text,
            top_k=None,
            truncation=True,
        )
        return _bot_probability(scores)


def _bot_probability(scores: List[Dict[str, float]]) -> float:
    configured_label = os.getenv("BOT_LABEL")
    if configured_label:
        for result in scores:
            if str(result["label"]).casefold() == configured_label.casefold():
                return float(result["score"])
        labels = ", ".join(str(result["label"]) for result in scores)
        raise RuntimeError(
            f"BOT_LABEL={configured_label!r} is not one of the model labels: {labels}"
        )

    bot_words = ("chatgpt", "fake", "generated", "machine", "bot", "ai")
    for result in scores:
        label = str(result["label"]).casefold()
        if any(word in label for word in bot_words):
            return float(result["score"])

    # BOT_LABEL can override this fallback for models with generic labels.
    for result in scores:
        if str(result["label"]).casefold() in {"label_1", "1"}:
            return float(result["score"])

    labels = ", ".join(str(result["label"]) for result in scores)
    raise RuntimeError(
        "Could not identify the bot label automatically. "
        f"Set BOT_LABEL to one of: {labels}"
    )


model_name = os.getenv("MODEL_NAME", DEFAULT_MODEL_NAME)
classifier = Classifier(model_name)

app = FastAPI(title="youare.bot classifier", version="1.0.0")


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "model_name": model_name}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    probability = classifier.predict_bot_probability(request.text)
    return PredictResponse(
        id=uuid4(),
        message_id=request.id,
        dialog_id=request.dialog_id,
        participant_index=request.participant_index,
        is_bot_probability=probability,
    )
