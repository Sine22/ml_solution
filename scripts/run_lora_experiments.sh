#!/usr/bin/env bash
set -euo pipefail

TRACKING_URI="${MLFLOW_TRACKING_URI:-http://127.0.0.1:5000}"
TRAIN_LIMIT="${TRAIN_LIMIT:-512}"
VAL_LIMIT="${VAL_LIMIT:-256}"
EPOCHS="${EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-16}"
MAX_LENGTH="${MAX_LENGTH:-128}"

COMMON_ARGS=(
  --tracking-uri "${TRACKING_URI}"
  --train-limit "${TRAIN_LIMIT}"
  --val-limit "${VAL_LIMIT}"
  --epochs "${EPOCHS}"
  --batch-size "${BATCH_SIZE}"
  --max-length "${MAX_LENGTH}"
)

.venv/bin/python scripts/train_lora_mlflow.py \
  "${COMMON_ARGS[@]}" \
  --run-name "lora-r4-alpha8-dropout005-lr3e-4" \
  --lora-rank 4 \
  --lora-alpha 8 \
  --lora-dropout 0.05 \
  --learning-rate 3e-4 \
  --notes "Baseline LoRA adapter: small rank, light dropout, higher learning rate."

.venv/bin/python scripts/train_lora_mlflow.py \
  "${COMMON_ARGS[@]}" \
  --run-name "lora-r8-alpha16-dropout010-lr2e-4" \
  --lora-rank 8 \
  --lora-alpha 16 \
  --lora-dropout 0.10 \
  --learning-rate 2e-4 \
  --notes "Wider LoRA adapter with moderate dropout and a lower learning rate."

.venv/bin/python scripts/train_lora_mlflow.py \
  "${COMMON_ARGS[@]}" \
  --run-name "lora-r8-alpha32-dropout020-lr1e-4" \
  --lora-rank 8 \
  --lora-alpha 32 \
  --lora-dropout 0.20 \
  --learning-rate 1e-4 \
  --notes "Same LoRA rank with larger alpha, heavier dropout, and the most conservative learning rate."

.venv/bin/python scripts/train_lora_mlflow.py \
  --tracking-uri "${TRACKING_URI}" \
  --train-limit "${BEST_TRAIN_LIMIT:-1024}" \
  --val-limit "${BEST_VAL_LIMIT:-384}" \
  --epochs "${BEST_EPOCHS:-2}" \
  --batch-size "${BATCH_SIZE}" \
  --max-length "${MAX_LENGTH}" \
  --run-name "lora-r16-alpha32-dropout005-lr5e-4-2epochs" \
  --lora-rank 16 \
  --lora-alpha 32 \
  --lora-dropout 0.05 \
  --learning-rate 5e-4 \
  --notes "Higher-capacity LoRA adapter trained for two epochs on a larger subset."
