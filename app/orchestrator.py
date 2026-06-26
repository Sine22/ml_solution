from __future__ import annotations

import os
from typing import Any

import requests
from fastapi import FastAPI, HTTPException

from app.llm import LLMError, generate_llm_reply
from app.schemas import EchoRequest, EchoResponse, PredictRequest, PredictResponse


DEFAULT_CLASSIFIER_URL = "http://127.0.0.1:8001/predict"


app = FastAPI(
    title="youare.bot orchestrator",
    description="Public gateway that forwards requests to internal services.",
    version="3.0.0",
)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "orchestrator",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
        "get_message": "/get_message",
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "classifier_url": os.getenv("CLASSIFIER_URL", DEFAULT_CLASSIFIER_URL),
        "llm_url": os.getenv("LLM_API_URL", "http://127.0.0.1:11434/v1/chat/completions"),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    try:
        response = requests.post(
            os.getenv("CLASSIFIER_URL", DEFAULT_CLASSIFIER_URL),
            json=request.model_dump(mode="json"),
            timeout=_float_from_environment("CLASSIFIER_TIMEOUT_SECONDS", 30.0),
        )
    except requests.RequestException as error:
        raise HTTPException(
            status_code=502,
            detail=f"Classifier request failed: {error}",
        ) from error

    if response.status_code >= 400:
        raise HTTPException(
            status_code=response.status_code,
            detail=_response_detail(response),
        )

    try:
        return PredictResponse.model_validate(response.json())
    except ValueError as error:
        raise HTTPException(
            status_code=502,
            detail="Classifier returned invalid JSON",
        ) from error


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


def _float_from_environment(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _response_detail(response: requests.Response) -> Any:
    try:
        body = response.json()
    except ValueError:
        return response.text
    if isinstance(body, dict) and "detail" in body:
        return body["detail"]
    return body
