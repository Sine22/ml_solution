from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool

from app.classifier import TextClassifier, classifier_from_environment
from app.history import ConversationHistory
from app.llm import LLMError, generate_llm_reply
from app.schemas import EchoRequest, EchoResponse, PredictRequest, PredictResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    classifier = classifier_from_environment()
    await run_in_threadpool(classifier.load)
    app.state.classifier = classifier
    app.state.history = ConversationHistory()
    yield


app = FastAPI(
    title="youare.bot LLM classifier",
    description="LLM chat API with Hugging Face text classification",
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "youare.bot LLM classifier",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
        "get_message": "/get_message",
    }


@app.get("/health")
def health() -> dict[str, Any]:
    classifier: TextClassifier = app.state.classifier
    return {
        "status": "ok",
        "model_name": classifier.model_name,
        "model_loaded": classifier.is_loaded,
    }


@app.post("/get_message", response_model=EchoResponse)
def get_message(request: EchoRequest) -> EchoResponse:
    try:
        new_msg_text = generate_llm_reply(request.last_msg_text)
    except LLMError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error

    return EchoResponse(
        new_msg_text=new_msg_text,
        dialog_id=request.dialog_id,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    classifier: TextClassifier = app.state.classifier
    history: ConversationHistory = app.state.history
    participant_text = history.append_and_render(
        dialog_id=request.dialog_id,
        participant_index=request.participant_index,
        message_id=request.id,
        text=request.text,
    )
    probability = classifier.predict_bot_probability(participant_text)
    return PredictResponse(
        id=uuid4(),
        message_id=request.id,
        dialog_id=request.dialog_id,
        participant_index=request.participant_index,
        is_bot_probability=probability,
    )
