from __future__ import annotations

import os
import threading
from typing import Any

from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline


DEFAULT_MODEL_NAME = "Hello-SimpleAI/chatgpt-detector-roberta"


class TextClassifier:
    def __init__(
        self,
        model_name: str,
        bot_label: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.bot_label = bot_label
        self._pipeline: Any = None
        self._predict_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    def load(self) -> None:
        if self._pipeline is not None:
            return

        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._pipeline = pipeline(
            "text-classification",
            model=model,
            tokenizer=tokenizer,
            device=-1,
        )

    def predict_bot_probability(self, text: str) -> float:
        if self._pipeline is None:
            raise RuntimeError("Classifier model has not been loaded")

        # Hugging Face pipelines are not guaranteed to be thread-safe.
        with self._predict_lock:
            scores = self._pipeline(
                text,
                top_k=None,
                truncation=True,
            )

        return _bot_probability(scores, self.bot_label)


def classifier_from_environment() -> TextClassifier:
    return TextClassifier(
        model_name=os.getenv("MODEL_NAME", DEFAULT_MODEL_NAME),
        bot_label=os.getenv("BOT_LABEL"),
    )


def _bot_probability(
    scores: list[dict[str, Any]],
    configured_label: str | None,
) -> float:
    if configured_label:
        for result in scores:
            if str(result["label"]).casefold() == configured_label.casefold():
                return _clamp_probability(result["score"])
        labels = ", ".join(str(result["label"]) for result in scores)
        raise RuntimeError(
            f"BOT_LABEL={configured_label!r} is not one of the model labels: {labels}"
        )

    bot_words = ("chatgpt", "fake", "generated", "machine", "bot", "ai")
    for result in scores:
        label = str(result["label"]).casefold()
        if any(word in label for word in bot_words):
            return _clamp_probability(result["score"])

    for result in scores:
        if str(result["label"]).casefold() in {"label_1", "1"}:
            return _clamp_probability(result["score"])

    labels = ", ".join(str(result["label"]) for result in scores)
    raise RuntimeError(
        "Could not identify the bot label automatically. "
        f"Set BOT_LABEL to one of: {labels}"
    )


def _clamp_probability(value: Any) -> float:
    probability = float(value)
    return max(0.0, min(1.0, probability))
