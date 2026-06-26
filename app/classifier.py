from __future__ import annotations

import os
import threading
from typing import Any, Protocol

from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline


DEFAULT_MODEL_NAME = "Hello-SimpleAI/chatgpt-detector-roberta"
DEFAULT_MLFLOW_MODEL_URI = "models:/bot-probability-classifier@champion"
DEFAULT_MLFLOW_TEXT_COLUMN = "text"


class BotProbabilityClassifier(Protocol):
    model_name: str
    source: str

    @property
    def is_loaded(self) -> bool:
        ...

    def load(self) -> None:
        ...

    def predict_bot_probability(self, text: str) -> float:
        ...


class TextClassifier:
    source = "huggingface"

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


class MlflowPyfuncClassifier:
    source = "mlflow"

    def __init__(
        self,
        tracking_uri: str,
        model_uri: str = DEFAULT_MLFLOW_MODEL_URI,
        text_column: str = DEFAULT_MLFLOW_TEXT_COLUMN,
    ) -> None:
        self.tracking_uri = tracking_uri
        self.model_uri = model_uri
        self.text_column = text_column
        self.model_name = model_uri
        self._model: Any = None
        self._predict_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return

        import mlflow
        import mlflow.pyfunc

        mlflow.set_tracking_uri(self.tracking_uri)
        self._model = mlflow.pyfunc.load_model(self.model_uri)

    def predict_bot_probability(self, text: str) -> float:
        if self._model is None:
            raise RuntimeError("MLflow model has not been loaded")

        import pandas as pd

        model_input = pd.DataFrame({self.text_column: [text]})
        with self._predict_lock:
            predictions = self._model.predict(model_input)
        return _extract_prediction_probability(predictions)


def classifier_from_environment() -> BotProbabilityClassifier:
    if os.getenv("CLASSIFIER_SOURCE", "").casefold() == "mlflow":
        return MlflowPyfuncClassifier(
            tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),
            model_uri=os.getenv("MLFLOW_MODEL_URI", DEFAULT_MLFLOW_MODEL_URI),
            text_column=os.getenv(
                "MLFLOW_MODEL_TEXT_COLUMN",
                DEFAULT_MLFLOW_TEXT_COLUMN,
            ),
        )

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


def _extract_prediction_probability(predictions: Any) -> float:
    if hasattr(predictions, "columns"):
        if "is_bot_probability" in predictions.columns:
            return _clamp_probability(predictions["is_bot_probability"].iloc[0])
        return _clamp_probability(predictions.iloc[0, 0])

    if hasattr(predictions, "iloc"):
        return _clamp_probability(predictions.iloc[0])

    if isinstance(predictions, dict):
        if "is_bot_probability" in predictions:
            return _clamp_probability(predictions["is_bot_probability"])
        first_value = next(iter(predictions.values()))
        return _clamp_probability(first_value)

    if isinstance(predictions, (list, tuple)):
        first_value = predictions[0]
        if isinstance(first_value, dict):
            return _clamp_probability(first_value["is_bot_probability"])
        return _clamp_probability(first_value)

    return _clamp_probability(predictions)
