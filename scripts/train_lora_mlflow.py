from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_zero_shot import make_participant_table

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DEFAULT_MODEL_NAME = "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"
DEFAULT_TARGET_MODULES = "query,value"


class ParticipantTextDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        frame: pd.DataFrame,
        tokenizer: Any,
        max_length: int,
    ) -> None:
        texts = frame["speaker_text"].fillna("").astype(str).tolist()
        encodings = tokenizer(
            texts,
            max_length=max_length,
            padding="max_length",
            truncation=True,
        )
        self.encodings = {
            key: torch.tensor(value, dtype=torch.long)
            for key, value in encodings.items()
        }
        self.labels = torch.tensor(frame["is_bot"].astype(int).tolist(), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = {key: value[index] for key, value in self.encodings.items()}
        item["labels"] = self.labels[index]
        return item


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune an NLP classifier with LoRA and log runs to MLflow.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/you-are-bot-2"))
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--experiment-name", default="you-are-bot-lora")
    parser.add_argument("--run-name", default=None)
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),
        help="MLflow tracking URI. Start MLflow UI/server first or pass file:./mlruns.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-rank", type=int, default=4)
    parser.add_argument("--lora-alpha", type=int, default=8)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-target-modules", default=DEFAULT_TARGET_MODULES)
    parser.add_argument(
        "--notes",
        default="Baseline LoRA adapter run.",
        help="Short note stored in MLflow for this run.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    train_path = args.data_dir / "train.json"
    labels_path = args.data_dir / "ytrain.csv"
    if not train_path.exists() or not labels_path.exists():
        raise FileNotFoundError(
            f"Expected {train_path} and {labels_path}. "
            "Download the You Are Bot! v2.0 data first."
        )

    with train_path.open(encoding="utf-8") as file:
        dialogs = json.load(file)
    labels = pd.read_csv(labels_path)
    examples = make_participant_table(dialogs, labels)
    train_frame, val_frame = train_test_split(
        examples,
        test_size=args.validation_size,
        stratify=examples["is_bot"],
        random_state=args.seed,
    )
    train_frame = limit_rows(train_frame, args.train_limit, args.seed)
    val_frame = limit_rows(val_frame, args.val_limit, args.seed + 1)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
        ignore_mismatched_sizes=True,
    )
    target_modules = [
        module.strip()
        for module in args.lora_target_modules.split(",")
        if module.strip()
    ]
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    trainable_params, total_params = count_parameters(model)

    device = get_device()
    model.to(device)

    train_loader = DataLoader(
        ParticipantTextDataset(train_frame, tokenizer, args.max_length),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        ParticipantTextDataset(val_frame, tokenizer, args.max_length),
        batch_size=args.batch_size,
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    run_name = args.run_name or build_run_name(args)
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("mlflow.note.content", args.notes)
        log_parameters(
            args=args,
            run_id=run.info.run_id,
            train_rows=len(train_frame),
            val_rows=len(val_frame),
            trainable_params=trainable_params,
            total_params=total_params,
            device=device,
            target_modules=target_modules,
        )
        mlflow.log_text(args.notes, "notes.txt")

        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(
                model=model,
                train_loader=train_loader,
                optimizer=optimizer,
                device=device,
                max_grad_norm=args.max_grad_norm,
            )
            val_metrics, val_predictions = evaluate_model(model, val_loader, device)
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            for name, value in val_metrics.items():
                mlflow.log_metric(name, value, step=epoch)
            print_epoch_summary(epoch, args.epochs, train_loss, val_metrics)

        log_model_artifacts(
            model=model,
            tokenizer=tokenizer,
            args=args,
            val_frame=val_frame,
            val_predictions=val_predictions,
            final_metrics=val_metrics,
            trainable_params=trainable_params,
            total_params=total_params,
        )

        print(f"MLflow run: {run.info.run_id}")
        print(f"Run URL: {args.tracking_uri}/#/experiments/{run.info.experiment_id}/runs/{run.info.run_id}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def limit_rows(frame: pd.DataFrame, limit: int | None, seed: int) -> pd.DataFrame:
    if limit is None or limit >= len(frame):
        return frame.reset_index(drop=True)
    limited, _ = train_test_split(
        frame,
        train_size=limit,
        stratify=frame["is_bot"],
        random_state=seed,
    )
    return limited.reset_index(drop=True)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return trainable, total


def build_run_name(args: argparse.Namespace) -> str:
    lr = f"{args.learning_rate:.0e}".replace("+", "")
    return (
        f"lora-r{args.lora_rank}-a{args.lora_alpha}-"
        f"d{args.lora_dropout:g}-lr{lr}"
    )


def log_parameters(
    *,
    args: argparse.Namespace,
    run_id: str,
    train_rows: int,
    val_rows: int,
    trainable_params: int,
    total_params: int,
    device: torch.device,
    target_modules: list[str],
) -> None:
    params = {
        "run_id": run_id,
        "model_name": args.model_name,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lora_target_modules": ",".join(target_modules),
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "weight_decay": args.weight_decay,
        "max_grad_norm": args.max_grad_norm,
        "max_length": args.max_length,
        "seed": args.seed,
        "validation_size": args.validation_size,
        "train_rows": train_rows,
        "val_rows": val_rows,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_percent": round(100 * trainable_params / total_params, 4),
        "device": str(device),
    }
    mlflow.log_params(params)


def train_one_epoch(
    *,
    model: torch.nn.Module,
    train_loader: DataLoader[dict[str, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_grad_norm: float,
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0
    for batch in train_loader:
        batch = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        batch_size = int(batch["labels"].shape[0])
        total_loss += float(loss.detach().cpu()) * batch_size
        total_examples += batch_size

    return total_loss / max(1, total_examples)


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    val_loader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
) -> tuple[dict[str, float], pd.DataFrame]:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    labels: list[int] = []
    probabilities: list[float] = []

    for batch in val_loader:
        batch = move_batch(batch, device)
        outputs = model(**batch)
        logits = outputs.logits.detach().cpu()
        probs = torch.softmax(logits, dim=-1)[:, 1].tolist()
        batch_labels = batch["labels"].detach().cpu().tolist()

        batch_size = int(batch["labels"].shape[0])
        total_loss += float(outputs.loss.detach().cpu()) * batch_size
        total_examples += batch_size
        labels.extend(int(label) for label in batch_labels)
        probabilities.extend(float(prob) for prob in probs)

    predictions = [1 if prob >= 0.5 else 0 for prob in probabilities]
    metrics = {
        "val_loss": total_loss / max(1, total_examples),
        "val_accuracy": float(accuracy_score(labels, predictions)),
        "val_precision": float(precision_score(labels, predictions, zero_division=0)),
        "val_recall": float(recall_score(labels, predictions, zero_division=0)),
        "val_f1": float(f1_score(labels, predictions, zero_division=0)),
    }
    predictions_frame = pd.DataFrame(
        {
            "is_bot": labels,
            "is_bot_probability": probabilities,
            "is_bot_prediction": predictions,
        }
    )
    return metrics, predictions_frame


def move_batch(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def print_epoch_summary(
    epoch: int,
    epochs: int,
    train_loss: float,
    val_metrics: dict[str, float],
) -> None:
    metric_bits = " ".join(
        f"{name}={value:.4f}" for name, value in sorted(val_metrics.items())
    )
    print(
        f"Epoch {epoch}/{epochs} "
        f"train_loss={train_loss:.4f} {metric_bits}"
    )


def log_model_artifacts(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    args: argparse.Namespace,
    val_frame: pd.DataFrame,
    val_predictions: pd.DataFrame,
    final_metrics: dict[str, float],
    trainable_params: int,
    total_params: int,
) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        adapter_path = temp_path / "lora_adapter"
        model.save_pretrained(adapter_path)
        (adapter_path / "base_model_name.txt").write_text(
            args.model_name,
            encoding="utf-8",
        )

        predictions = val_frame.reset_index(drop=True)[
            ["dialog_id", "participant_index", "speaker_text", "is_bot"]
        ].copy()
        predictions["is_bot_probability"] = val_predictions["is_bot_probability"]
        predictions["is_bot_prediction"] = val_predictions["is_bot_prediction"]
        predictions.to_csv(temp_path / "validation_predictions.csv", index=False)

        metadata = {
            "model_name": args.model_name,
            "lora": {
                "rank": args.lora_rank,
                "alpha": args.lora_alpha,
                "dropout": args.lora_dropout,
                "target_modules": args.lora_target_modules,
            },
            "training": {
                "learning_rate": args.learning_rate,
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "max_length": args.max_length,
            },
            "final_validation_metrics": final_metrics,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "trainable_percent": (
                100 * trainable_params / total_params if total_params else math.nan
            ),
            "notes": args.notes,
        }
        (temp_path / "run_summary.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        mlflow.log_artifacts(str(adapter_path), artifact_path="lora_adapter")
        mlflow.log_artifact(str(temp_path / "validation_predictions.csv"))
        mlflow.log_artifact(str(temp_path / "run_summary.json"))

        local_output = PROJECT_ROOT / "artifacts" / "lora-mlflow" / build_run_name(args)
        if local_output.exists():
            shutil.rmtree(local_output)
        shutil.copytree(adapter_path, local_output / "lora_adapter")
        shutil.copy2(temp_path / "validation_predictions.csv", local_output)
        shutil.copy2(temp_path / "run_summary.json", local_output)


if __name__ == "__main__":
    main()
