# You Are Bot! v2.0 zero-shot classifier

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
