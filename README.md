# youare.bot classifier homework

This repository exposes the requested HTTP contract:

- `GET /health`
- `POST /predict`
- request fields: `text`, `dialog_id`, `id`, `participant_index`
- response fields: `id`, `message_id`, `dialog_id`, `participant_index`,
  `is_bot_probability`

## Setup and run

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The default model is `Hello-SimpleAI/chatgpt-detector-roberta`.

To try another Hugging Face classifier:

```bash
MODEL_NAME=openai-community/roberta-base-openai-detector \
  .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

If a model uses unusual class labels, set `BOT_LABEL` to its generated-text
label.

The completed observations and measurements are in [HOMEWORK.md](HOMEWORK.md).
