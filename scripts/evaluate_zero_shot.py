from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.classifier import classifier_from_environment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the zero-shot classifier on You Are Bot! v2.0.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/you-are-bot-2"),
        help="Directory containing train.json and ytrain.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/zero-shot-evaluation"),
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional participant-row limit for a quick smoke test.",
    )
    return parser.parse_args()


def make_participant_table(
    dialogs: dict[str, list[dict[str, Any]]],
    labels: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for dialog_id, messages in dialogs.items():
        messages_sorted = sorted(
            messages,
            key=lambda message: int(message.get("message", 0)),
        )
        participant_ids = sorted(
            {int(message["participant_index"]) for message in messages_sorted}
        )
        for participant_index in participant_ids:
            speaker_messages = [
                str(message.get("text") or "")
                for message in messages_sorted
                if int(message["participant_index"]) == participant_index
            ]
            rows.append(
                {
                    "dialog_id": dialog_id,
                    "participant_index": participant_index,
                    "speaker_text": "\n".join(speaker_messages),
                    "n_messages": len(speaker_messages),
                }
            )

    examples = pd.DataFrame(rows)
    labels = labels.copy()
    labels["participant_index"] = labels["participant_index"].astype(int)
    labels["is_bot"] = labels["is_bot"].astype(int)
    examples = examples.merge(
        labels,
        on=["dialog_id", "participant_index"],
        how="left",
        validate="one_to_one",
    )
    missing = int(examples["is_bot"].isna().sum())
    if missing:
        raise ValueError(f"{missing} participant rows have no label")
    examples["is_bot"] = examples["is_bot"].astype(int)
    return examples


def evaluate(
    examples: pd.DataFrame,
    batch_size: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    classifier = classifier_from_environment()
    load_started = time.perf_counter()
    classifier.load()
    load_seconds = time.perf_counter() - load_started

    probabilities: list[float] = []
    batch_latencies: list[float] = []
    texts = examples["speaker_text"].fillna("").astype(str).tolist()
    inference_started = time.perf_counter()
    for offset in range(0, len(texts), batch_size):
        batch = texts[offset : offset + batch_size]
        batch_started = time.perf_counter()
        probabilities.extend(
            classifier.predict_bot_probabilities(batch, batch_size=batch_size)
        )
        batch_latencies.append(time.perf_counter() - batch_started)
        print(f"Scored {len(probabilities):,}/{len(texts):,} participant rows")
    inference_seconds = time.perf_counter() - inference_started

    predictions = examples.copy()
    predictions["is_bot_probability"] = probabilities
    predictions["is_bot_prediction"] = (
        predictions["is_bot_probability"] >= 0.5
    ).astype(int)

    y_true = predictions["is_bot"]
    y_probability = predictions["is_bot_probability"].clip(1e-7, 1 - 1e-7)
    y_pred = predictions["is_bot_prediction"]
    per_example_ms = [
        latency * 1000 / min(batch_size, len(texts) - index * batch_size)
        for index, latency in enumerate(batch_latencies)
    ]

    metrics = {
        "model_name": classifier.model_name,
        "human_hypothesis": classifier.human_hypothesis,
        "bot_hypothesis": classifier.bot_hypothesis,
        "num_dialogues": int(predictions["dialog_id"].nunique()),
        "num_participants": int(len(predictions)),
        "num_human": int((y_true == 0).sum()),
        "num_bot": int((y_true == 1).sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_probability)),
        "log_loss": float(log_loss(y_true, y_probability, labels=[0, 1])),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "model_load_seconds": load_seconds,
        "inference_seconds": inference_seconds,
        "rows_per_second": len(predictions) / inference_seconds,
        "batch_size": batch_size,
        "p50_latency_ms_per_row": statistics.median(per_example_ms),
        "p95_latency_ms_per_row": _percentile(per_example_ms, 0.95),
    }
    return metrics, predictions


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = round((len(ordered) - 1) * percentile)
    return ordered[index]


def main() -> None:
    args = parse_args()
    train_path = args.data_dir / "train.json"
    labels_path = args.data_dir / "ytrain.csv"
    if not train_path.exists() or not labels_path.exists():
        raise FileNotFoundError(
            f"Expected {train_path} and {labels_path}. "
            "Download the competition data first."
        )

    with train_path.open(encoding="utf-8") as file:
        dialogs = json.load(file)
    labels = pd.read_csv(labels_path)
    examples = make_participant_table(dialogs, labels)
    if args.limit is not None:
        examples = examples.head(args.limit).copy()

    metrics, predictions = evaluate(examples, batch_size=args.batch_size)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.json"
    predictions_path = args.output_dir / "predictions.csv"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    predictions.to_csv(predictions_path, index=False)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Wrote {metrics_path}")
    print(f"Wrote {predictions_path}")


if __name__ == "__main__":
    main()
