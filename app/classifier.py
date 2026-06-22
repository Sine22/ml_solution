from __future__ import annotations

import os
import threading
from typing import Any, Sequence

from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline


DEFAULT_MODEL_NAME = "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"
DEFAULT_HUMAN_HYPOTHESIS = "This speaker is human."
DEFAULT_BOT_HYPOTHESIS = "This speaker is a bot."


class TextClassifier:
    def __init__(
        self,
        model_name: str,
        human_hypothesis: str = DEFAULT_HUMAN_HYPOTHESIS,
        bot_hypothesis: str = DEFAULT_BOT_HYPOTHESIS,
    ) -> None:
        self.model_name = model_name
        self.human_hypothesis = human_hypothesis
        self.bot_hypothesis = bot_hypothesis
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
        model.eval()
        self._pipeline = pipeline(
            "zero-shot-classification",
            model=model,
            tokenizer=tokenizer,
            device=-1,
        )

    def predict_bot_probability(self, text: str) -> float:
        return self.predict_bot_probabilities([text], batch_size=1)[0]

    def predict_bot_probabilities(
        self,
        texts: Sequence[str],
        batch_size: int = 8,
    ) -> list[float]:
        if self._pipeline is None:
            raise RuntimeError("Classifier model has not been loaded")
        if not texts:
            return []

        labels = [self.human_hypothesis, self.bot_hypothesis]
        with self._predict_lock:
            results = self._pipeline(
                list(texts),
                candidate_labels=labels,
                hypothesis_template="{}",
                multi_label=True,
                truncation=True,
                batch_size=batch_size,
            )

        if isinstance(results, dict):
            results = [results]
        return [self._bot_probability(result) for result in results]

    def _bot_probability(self, result: dict[str, Any]) -> float:
        scores = {
            str(label): float(score)
            for label, score in zip(result["labels"], result["scores"])
        }
        human_score = scores.get(self.human_hypothesis, 0.0)
        bot_score = scores.get(self.bot_hypothesis, 0.0)
        denominator = human_score + bot_score
        if denominator <= 0:
            return 0.5
        return _clamp_probability(bot_score / denominator)


def classifier_from_environment() -> TextClassifier:
    return TextClassifier(
        model_name=os.getenv("MODEL_NAME", DEFAULT_MODEL_NAME),
        human_hypothesis=os.getenv(
            "HUMAN_HYPOTHESIS",
            DEFAULT_HUMAN_HYPOTHESIS,
        ),
        bot_hypothesis=os.getenv(
            "BOT_HYPOTHESIS",
            DEFAULT_BOT_HYPOTHESIS,
        ),
    )


def _clamp_probability(value: Any) -> float:
    probability = float(value)
    return max(0.0, min(1.0, probability))
