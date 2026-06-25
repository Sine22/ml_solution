from __future__ import annotations

from uuid import UUID

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.classifier import TextClassifier
from app.history import ConversationHistory


class FakeClassifier:
    model_name = "test-model"
    human_hypothesis = "This speaker is human."
    bot_hypothesis = "This speaker is a bot."
    is_loaded = False

    def load(self) -> None:
        self.is_loaded = True

    def predict_bot_probability(self, text: str) -> float:
        return 0.75 if "AI" in text else 0.25


def test_bot_reply_and_prediction_contract(monkeypatch):
    classifier = FakeClassifier()
    monkeypatch.setattr(
        main,
        "classifier_from_environment",
        lambda: classifier,
    )
    monkeypatch.setattr(
        main,
        "generate_llm_reply",
        lambda prompt: f"LLM says: {prompt}",
    )

    with TestClient(main.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {
            "status": "ok",
            "model_name": "test-model",
            "model_loaded": True,
        }

        root = client.get("/")
        assert root.status_code == 200
        assert root.json()["predict"] == "/predict"

        dialog_id = "9f4c8d2a-3b6e-4c1f-9a27-0e7d6b5c2a11"
        message_id = "1a7b9c3d-2e4f-4a6b-8c1d-5e9f0a2b3c44"
        reply = client.post(
            "/get_message",
            json={
                "dialog_id": dialog_id,
                "last_msg_text": "Hello",
                "last_message_id": message_id,
            },
        )
        assert reply.status_code == 200
        assert reply.json() == {
            "new_msg_text": "LLM says: Hello",
            "dialog_id": dialog_id,
        }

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


def test_predict_rejects_invalid_uuids(monkeypatch):
    monkeypatch.setattr(
        main,
        "classifier_from_environment",
        FakeClassifier,
    )

    with TestClient(main.app) as client:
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
    monkeypatch.setattr(
        main,
        "classifier_from_environment",
        FakeClassifier,
    )

    def raise_llm_error(prompt: str) -> str:
        raise main.LLMError("LLM is unavailable")

    monkeypatch.setattr(main, "generate_llm_reply", raise_llm_error)

    with TestClient(main.app) as client:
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
    result = {
        "labels": [
            classifier.bot_hypothesis,
            classifier.human_hypothesis,
        ],
        "scores": [0.6, 0.2],
    }

    assert classifier._bot_probability(result) == pytest.approx(0.75)


def test_history_is_participant_scoped_and_idempotent():
    history = ConversationHistory()
    dialog_id = UUID("9f4c8d2a-3b6e-4c1f-9a27-0e7d6b5c2a11")
    first_id = UUID("1a7b9c3d-2e4f-4a6b-8c1d-5e9f0a2b3c44")
    second_id = UUID("6c2f8e91-7a35-4d0b-9e28-1f4a6c8b2d55")

    assert history.append_and_render(dialog_id, 0, first_id, "Hello") == "Hello"
    assert (
        history.append_and_render(dialog_id, 0, second_id, "How are you?")
        == "Hello\nHow are you?"
    )
    assert history.append_and_render(dialog_id, 1, first_id, "Hi") == "Hi"
    assert (
        history.append_and_render(dialog_id, 0, first_id, "Hello!")
        == "How are you?\nHello!"
    )
