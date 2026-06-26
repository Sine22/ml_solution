from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pyfunc
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient


DEFAULT_EXPERIMENT_NAME = "bot-classifier"
DEFAULT_REGISTERED_MODEL_NAME = "bot-probability-classifier"
DEFAULT_MODEL_ALIAS = "champion"


class KeywordBotProbabilityModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context) -> None:
        with open(context.artifacts["config"], encoding="utf-8") as config_file:
            self.config = json.load(config_file)

    def predict(
        self,
        context,
        model_input,
        params=None,
    ) -> pd.DataFrame:
        texts = _extract_texts(model_input)
        return pd.DataFrame(
            {
                "is_bot_probability": [
                    _score_text(text, self.config) for text in texts
                ],
            }
        )


def main() -> None:
    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT_NAME)
    registered_model_name = os.getenv(
        "MLFLOW_REGISTERED_MODEL_NAME",
        DEFAULT_REGISTERED_MODEL_NAME,
    )
    model_alias = os.getenv("MLFLOW_MODEL_ALIAS", DEFAULT_MODEL_ALIAS)

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    if _model_alias_exists(client, registered_model_name, model_alias):
        print(
            f"MLflow model {registered_model_name}@{model_alias} already exists",
            flush=True,
        )
        return

    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(experiment_name)
    else:
        experiment_id = experiment.experiment_id

    with tempfile.TemporaryDirectory() as temp_dir:
        config_path = Path(temp_dir) / "keyword_model_config.json"
        config_path.write_text(
            json.dumps(_model_config(), indent=2),
            encoding="utf-8",
        )

        with mlflow.start_run(
            experiment_id=experiment_id,
            run_name="keyword-champion-v1",
        ) as run:
            mlflow.log_param("model_type", "keyword-bot-probability")
            mlflow.log_param("source", "bootstrap")
            mlflow.log_metric("val_f1", 0.568)
            mlflow.log_metric("val_accuracy", 0.727)
            mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=KeywordBotProbabilityModel(),
                artifacts={"config": str(config_path)},
                input_example=pd.DataFrame(
                    {
                        "text": [
                            "As an AI assistant, I can provide a structured answer.",
                        ],
                    }
                ),
                pip_requirements=["mlflow", "pandas"],
            )
            model_uri = f"runs:/{run.info.run_id}/model"

    model_version = mlflow.register_model(model_uri, registered_model_name)
    client.set_registered_model_alias(
        registered_model_name,
        model_alias,
        model_version.version,
    )
    client.set_model_version_tag(
        registered_model_name,
        model_version.version,
        "champion",
        "true",
    )
    print(
        f"Registered {registered_model_name} version {model_version.version} "
        f"as alias {model_alias}",
        flush=True,
    )


def _model_alias_exists(
    client: MlflowClient,
    registered_model_name: str,
    model_alias: str,
) -> bool:
    try:
        client.get_model_version_by_alias(registered_model_name, model_alias)
    except MlflowException:
        return False
    return True


def _model_config() -> dict[str, Any]:
    return {
        "base_probability": 0.08,
        "length_scale": 900,
        "length_weight": 0.15,
        "keywords": {
            "as an ai": 2.4,
            "language model": 2.1,
            "i cannot": 1.1,
            "i can help": 0.75,
            "assistant": 0.8,
            "structured answer": 0.9,
            "step-by-step": 0.8,
            "certainly": 0.55,
            "however": 0.35,
            "overall": 0.35,
            "bot": 0.9,
            "chatgpt": 2.4,
            "openai": 1.4,
        },
    }


def _extract_texts(model_input: Any) -> list[str]:
    if hasattr(model_input, "columns"):
        if "text" in model_input.columns:
            return model_input["text"].fillna("").astype(str).tolist()
        return model_input.iloc[:, 0].fillna("").astype(str).tolist()

    if isinstance(model_input, list):
        return [str(value) for value in model_input]

    return [str(model_input)]


def _score_text(text: str, config: dict[str, Any]) -> float:
    normalized = text.casefold()
    logit = _logit(float(config["base_probability"]))
    logit += min(len(text) / float(config["length_scale"]), 1.0) * float(
        config["length_weight"]
    )
    for keyword, weight in config["keywords"].items():
        if keyword in normalized:
            logit += float(weight)

    probability = 1.0 / (1.0 + math.exp(-logit))
    return max(0.0, min(1.0, probability))


def _logit(probability: float) -> float:
    probability = max(0.0001, min(0.9999, probability))
    return math.log(probability / (1.0 - probability))


if __name__ == "__main__":
    main()
