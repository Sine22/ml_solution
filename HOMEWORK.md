# You Are Bot! v2.0 MLflow LoRA experiments

## MLflow tracking submission

Screenshot of the MLflow UI with the logged LoRA runs:

![MLflow UI with LoRA runs](docs/mlflow-ui-runs.png)

The MLflow tracking store is committed under `mlruns/`. To view the run
comparison UI from this checkout:

```bash
.venv/bin/python -m pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/mlflow server \
  --backend-store-uri ./mlruns \
  --default-artifact-root ./mlruns \
  --host 127.0.0.1 \
  --port 5000
```

Open <http://127.0.0.1:5000> and select the `you-are-bot-lora` experiment.

To reproduce the sweep:

```bash
./scripts/run_lora_experiments.sh
```

The script follows the MLflow quickstart flow: start the MLflow server, set the
tracking URI to `http://127.0.0.1:5000`, then train and log runs.

## LoRA setup

Base NLP model:

```text
MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli
```

Task: binary sequence classification for whether a participant is a bot.
Training examples are built from `train.json` by concatenating messages for
each `(dialog_id, participant_index)` and joining labels from `ytrain.csv`.

Every MLflow run logs:

- model name;
- LoRA rank, alpha, dropout, and target modules;
- learning rate, batch size, epochs, max sequence length, train rows, and
  validation rows;
- validation loss, accuracy, F1, precision, and recall;
- PEFT adapter weights as `lora_adapter/adapter_model.safetensors`;
- validation predictions, `run_summary.json`, and a short note.

## Logged runs

| Run | LoRA config | Training config | Validation metrics |
|---|---|---|---|
| `lora-r16-alpha32-dropout005-lr5e-4-2epochs` | rank 16, alpha 32, dropout 0.05 | lr 5e-4, batch 16, 2 epochs, 1,024 train rows, 384 validation rows | accuracy 0.7266, F1 0.5679, precision 0.8023, recall 0.4395, loss 0.5631 |
| `lora-r8-alpha16-dropout010-lr2e-4` | rank 8, alpha 16, dropout 0.10 | lr 2e-4, batch 16, 1 epoch, 512 train rows, 256 validation rows | accuracy 0.6367, F1 0.2677, precision 0.7727, recall 0.1619, loss 0.6463 |
| `lora-r4-alpha8-dropout005-lr3e-4` | rank 4, alpha 8, dropout 0.05 | lr 3e-4, batch 16, 1 epoch, 512 train rows, 256 validation rows | accuracy 0.6367, F1 0.2677, precision 0.7727, recall 0.1619, loss 0.6474 |
| `lora-r8-alpha32-dropout020-lr1e-4` | rank 8, alpha 32, dropout 0.20 | lr 1e-4, batch 16, 1 epoch, 512 train rows, 256 validation rows | accuracy 0.6367, F1 0.2560, precision 0.8000, recall 0.1524, loss 0.6644 |

## Best run

The best run is `lora-r16-alpha32-dropout005-lr5e-4-2epochs`. It has the
highest validation F1 (`0.5679`), highest accuracy (`0.7266`), and lowest
validation loss (`0.5631`). It also improves recall substantially over the
one-epoch runs while keeping precision high, so it catches more bot
participants without becoming much noisier.

# Previous zero-shot baseline

Evaluated locally on June 22, 2026, on Apple Silicon CPU.

## Dataset

The Kaggle archive was downloaded after accepting the competition rules:

```text
data/you-are-bot-2/
├── sample_submission.csv
├── test.json
├── train.json
├── ytest.csv
└── ytrain.csv
```

The current archive contains:

- 1,516 labeled dialogues
- 3,032 labeled participants
- 1,795 human participants
- 1,237 bot participants

The evaluator creates one example per `(dialog_id, participant_index)` and
joins only that participant's messages in chronological order. This matches
the target represented by `ytrain.csv`.

## Model

```text
MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli
```

This is a six-layer multilingual NLI checkpoint with Russian and English
support. It compares two explicit hypotheses:

```text
This speaker is human.
This speaker is a bot.
```

The two entailment scores are normalized into a bot probability. No model
weights are trained on the competition data.

## Local quality

Full-dataset zero-shot evaluation:

| Metric | Value |
|---|---:|
| Accuracy | 0.4697 |
| ROC AUC | 0.5365 |
| Log loss | 0.8792 |
| Precision | 0.4183 |
| Recall | 0.7680 |
| F1 | 0.5416 |
| Throughput | 113.0 participant rows/sec |
| p50 latency per row | 5.60 ms |
| p95 latency per row | 28.17 ms |

Confusion matrix at threshold `0.5`:

| Actual / predicted | Human | Bot |
|---|---:|---:|
| Human | 474 | 1,321 |
| Bot | 287 | 950 |

The model is only slightly better than random ranking and is strongly biased
toward predicting bot. Literal mentions such as “ты бот” often cause false
positives, while bots claiming to be human often cause false negatives. The
result is useful as a no-training reference, but not a strong production
classifier without calibration, better dialogue features, or fine-tuning.

Reproduce:

```bash
.venv/bin/python scripts/evaluate_zero_shot.py --batch-size 16
```

Outputs:

```text
artifacts/zero-shot-evaluation/metrics.json
artifacts/zero-shot-evaluation/predictions.csv
```

## FastAPI integration

The `/predict` request and response schemas remain unchanged. The model loads
once at startup, and the service keeps bounded in-memory message history per
`(dialog_id, participant_index)` so each prediction uses the speaker history
available so far.

Health check:

```json
{
  "status": "ok",
  "model_name": "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli",
  "model_loaded": true
}
```

The API contract tests pass:

```text
4 passed
```
