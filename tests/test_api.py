from __future__ import annotations

from uuid import UUID

import pytest
from fastapi.testclient import TestClient

import app.classifier_service as classifier_service
import app.llm as llm
import app.orchestrator as orchestrator
from app.classifier import TextClassifier, _bot_probability, _extract_prediction_probability


class FakeClassifier:
    model_name = "test-model"
    source = "test"
    is_loaded = False

    def load(self) -> None:
        self.is_loaded = True

    def predict_bot_probability(self, text: str) -> float:
        return 0.75 if "AI" in text else 0.25


class StubResponse:
    def __init__(self, status_code: int, body: dict):
        self.status_code = status_code
        self._body = body
        self.text = str(body)

    def json(self) -> dict:
        return self._body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(self.text)


def test_classifier_service_prediction_contract(monkeypatch):
    classifier = FakeClassifier()
    monkeypatch.setattr(
        classifier_service,
        "classifier_from_environment",
        lambda: classifier,
    )

    with TestClient(classifier_service.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {
            "status": "ok",
            "source": "test",
            "model_name": "test-model",
            "model_loaded": True,
        }

        dialog_id = "9f4c8d2a-3b6e-4c1f-9a27-0e7d6b5c2a11"
        message_id = "1a7b9c3d-2e4f-4a6b-8c1d-5e9f0a2b3c44"
        prediction = client.post(
            "/predict",
            json={
                "text": "AI response",
                "dialog_id": dialog_id,
                "id": message_id,
                "participant_index": 1,
            },
        )

    assert prediction.status_code == 200
    body = prediction.json()
    UUID(body["id"])
    assert body["message_id"] == message_id
    assert body["dialog_id"] == dialog_id
    assert body["participant_index"] == 1
    assert body["is_bot_probability"] == 0.75


def test_orchestrator_forwards_predict_to_classifier(monkeypatch):
    seen = {}

    def fake_post(url, json, timeout):
        seen["url"] = url
        seen["json"] = json
        seen["timeout"] = timeout
        return StubResponse(
            200,
            {
                "id": "814c9637-5f4a-4633-84d2-f86c7fa62a48",
                "message_id": json["id"],
                "dialog_id": json["dialog_id"],
                "participant_index": json["participant_index"],
                "is_bot_probability": 0.42,
            },
        )

    monkeypatch.setenv("CLASSIFIER_URL", "http://classifier:8000/predict")
    monkeypatch.setattr(orchestrator.requests, "post", fake_post)

    with TestClient(orchestrator.app) as client:
        response = client.post(
            "/predict",
            json={
                "text": "Hello",
                "dialog_id": "9f4c8d2a-3b6e-4c1f-9a27-0e7d6b5c2a11",
                "id": "1a7b9c3d-2e4f-4a6b-8c1d-5e9f0a2b3c44",
                "participant_index": 0,
            },
        )

    assert response.status_code == 200
    assert seen["url"] == "http://classifier:8000/predict"
    assert seen["json"]["text"] == "Hello"
    assert response.json()["is_bot_probability"] == 0.42


def test_orchestrator_forwards_get_message_to_llm(monkeypatch):
    seen = {}

    def fake_post(url, json, timeout):
        seen["url"] = url
        seen["json"] = json
        seen["timeout"] = timeout
        return StubResponse(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": "A real answer from the LLM service.",
                        },
                    },
                ],
            },
        )

    monkeypatch.setenv("LLM_API_URL", "http://llm:11434/v1/chat/completions")
    monkeypatch.setattr(llm.requests, "post", fake_post)

    with TestClient(orchestrator.app) as client:
        response = client.post(
            "/get_message",
            json={
                "dialog_id": "9f4c8d2a-3b6e-4c1f-9a27-0e7d6b5c2a11",
                "last_msg_text": "Hello",
                "last_message_id": "1a7b9c3d-2e4f-4a6b-8c1d-5e9f0a2b3c44",
            },
        )

    assert response.status_code == 200
    assert seen["url"] == "http://llm:11434/v1/chat/completions"
    assert seen["json"]["messages"][-1]["content"] == "Hello"
    assert response.json() == {
        "new_msg_text": "A real answer from the LLM service.",
        "dialog_id": "9f4c8d2a-3b6e-4c1f-9a27-0e7d6b5c2a11",
    }


def test_predict_rejects_invalid_uuids(monkeypatch):
    monkeypatch.setattr(
        classifier_service,
        "classifier_from_environment",
        FakeClassifier,
    )

    with TestClient(classifier_service.app) as client:
        response = client.post(
            "/predict",
            json={
                "text": "Hello",
                "dialog_id": "not-a-uuid",
                "id": "also-not-a-uuid",
                "participant_index": 0,
            },
        )

    assert response.status_code == 422


def test_get_message_reports_llm_errors(monkeypatch):
    def raise_llm_error(prompt: str) -> str:
        raise orchestrator.LLMError("LLM is unavailable")

    monkeypatch.setattr(orchestrator, "generate_llm_reply", raise_llm_error)

    with TestClient(orchestrator.app) as client:
        response = client.post(
            "/get_message",
            json={
                "dialog_id": "9f4c8d2a-3b6e-4c1f-9a27-0e7d6b5c2a11",
                "last_msg_text": "Hello",
                "last_message_id": "1a7b9c3d-2e4f-4a6b-8c1d-5e9f0a2b3c44",
            },
        )

    assert response.status_code == 502
    assert response.json() == {"detail": "LLM is unavailable"}


def test_zero_shot_scores_are_normalized_to_bot_probability():
    classifier = TextClassifier("test-model")
    scores = [
        {"label": "human", "score": 0.25},
        {"label": "bot", "score": 0.75},
    ]

    assert _bot_probability(scores, configured_label=None) == pytest.approx(0.75)
    assert _bot_probability(scores, configured_label="bot") == pytest.approx(0.75)
    assert _extract_prediction_probability([0.75]) == pytest.approx(0.75)
    assert classifier.source == "huggingface"
