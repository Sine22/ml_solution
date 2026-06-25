from __future__ import annotations

from uuid import UUID

import httpx
import pytest
from fastapi.testclient import TestClient

from api_service import main as api_main
from classifier_service import main as classifier_main


def test_classifier_predicts_bot_probability() -> None:
    with TestClient(classifier_main.app) as client:
        response = client.post(
            "/predict",
            json={"text": "As an AI assistant, I can provide a structured answer."},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["label"] in {"bot", "human"}
    assert 0.0 <= body["is_bot_probability"] <= 1.0
    assert body["model_name"] == "keyword-bot-classifier"


def test_api_predict_calls_classifier_and_stores_result(monkeypatch: pytest.MonkeyPatch) -> None:
    stored = {}
    original_async_client = httpx.AsyncClient

    async def fake_create_db_pool():
        return None

    async def fake_store_prediction(pool, text, prediction):
        stored["pool"] = pool
        stored["text"] = text
        stored["prediction"] = prediction

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/predict"
        return httpx.Response(
            200,
            json={
                "label": "bot",
                "is_bot_probability": 0.91,
                "model_name": "test-classifier",
                "model_version": "test-v1",
            },
        )

    monkeypatch.setenv("CLASSIFIER_URL", "http://classifier.internal")
    monkeypatch.setattr(api_main, "create_db_pool", fake_create_db_pool)
    monkeypatch.setattr(api_main, "store_prediction", fake_store_prediction)
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda timeout: original_async_client(
            transport=httpx.MockTransport(handler),
            base_url="http://classifier.internal",
        ),
    )

    with TestClient(api_main.app) as client:
        response = client.post("/predict", json={"text": "Hello"})

    assert response.status_code == 200
    body = response.json()
    UUID(body["id"])
    UUID(body["message_id"])
    UUID(body["dialog_id"])
    assert body["participant_index"] == 0
    assert body["label"] == "bot"
    assert body["is_bot_probability"] == 0.91
    assert stored["text"] == "Hello"
    assert stored["prediction"].model_name == "test-classifier"


def test_api_ready_checks_classifier_and_database(monkeypatch: pytest.MonkeyPatch) -> None:
    original_async_client = httpx.AsyncClient

    async def fake_create_db_pool():
        return None

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/ready"
        return httpx.Response(
            200,
            json={
                "status": "ready",
                "model_name": "test-classifier",
                "model_version": "test-v1",
            },
        )

    monkeypatch.setenv("CLASSIFIER_URL", "http://classifier.internal")
    monkeypatch.setattr(api_main, "create_db_pool", fake_create_db_pool)
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda timeout: original_async_client(
            transport=httpx.MockTransport(handler),
            base_url="http://classifier.internal",
        ),
    )

    with TestClient(api_main.app) as client:
        response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "classifier": {
            "status": "ready",
            "model_name": "test-classifier",
            "model_version": "test-v1",
        },
        "database": {"status": "disabled"},
    }
