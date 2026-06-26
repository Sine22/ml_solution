# Bot classifier microservices

This repository turns the original quick-start FastAPI app into a small
microservice architecture:

- `mlflow` stores experiment metadata, model artifacts, and the model registry.
- `classifier` is an internal FastAPI service that loads the `champion` model
  from MLflow and exposes `POST /predict`.
- `llm` is an internal llama.cpp server with an OpenAI-style
  `POST /v1/chat/completions` endpoint.
- `orchestrator` is the public FastAPI gateway. It does not load or run the
  classifier model; it only forwards to the internal services.

Inside Docker Compose, services call each other by service name:

- `orchestrator -> classifier`: `http://classifier:8000/predict`
- `orchestrator -> llm`: `http://llm:11434/v1/chat/completions`

## Submission links

- GitHub repository: <https://github.com/Sine22/ml_solution>
- `docker-compose.yaml`:
  <https://github.com/Sine22/ml_solution/blob/main/docker-compose.yaml>

## Run with Docker Compose

```bash
docker compose up --build
```

Open:

- Public orchestrator API: <http://127.0.0.1:8000/docs>
- MLflow UI: <http://127.0.0.1:5000>

The first run may take a few minutes because Docker builds the Python image and
the llama.cpp container downloads the small Qwen GGUF model. The model is cached
in the `llama-cache` Docker volume after that.

The MLflow service bootstraps a reproducible local champion model into the
registered model `bot-probability-classifier` with alias `champion` when the
`mlflow-data` volume is empty. The classifier service then loads:

```text
models:/bot-probability-classifier@champion
```

## Test the public endpoints

In another terminal, after the stack is ready:

```bash
curl -sS -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "text": "As an AI assistant, I can help with a structured answer.",
    "dialog_id": "9f4c8d2a-3b6e-4c1f-9a27-0e7d6b5c2a11",
    "id": "1a7b9c3d-2e4f-4a6b-8c1d-5e9f0a2b3c44",
    "participant_index": 0
  }'
```

Expected shape:

```json
{
  "id": "814c9637-5f4a-4633-84d2-f86c7fa62a48",
  "message_id": "1a7b9c3d-2e4f-4a6b-8c1d-5e9f0a2b3c44",
  "dialog_id": "9f4c8d2a-3b6e-4c1f-9a27-0e7d6b5c2a11",
  "participant_index": 0,
  "is_bot_probability": 0.72
}
```

`is_bot_probability` must be between `0.0` and `1.0`.

```bash
curl -sS -X POST http://127.0.0.1:8000/get_message \
  -H "Content-Type: application/json" \
  -d '{
    "dialog_id": "9f4c8d2a-3b6e-4c1f-9a27-0e7d6b5c2a11",
    "last_msg_text": "Give me one sentence about Docker Compose.",
    "last_message_id": "1a7b9c3d-2e4f-4a6b-8c1d-5e9f0a2b3c44"
  }'
```

Expected shape:

```json
{
  "new_msg_text": "Docker Compose lets you run multiple services together from one YAML file.",
  "dialog_id": "9f4c8d2a-3b6e-4c1f-9a27-0e7d6b5c2a11"
}
```

## API contracts

### `POST /predict`

Request:

```json
{
  "text": "Hello",
  "dialog_id": "9f4c8d2a-3b6e-4c1f-9a27-0e7d6b5c2a11",
  "id": "1a7b9c3d-2e4f-4a6b-8c1d-5e9f0a2b3c44",
  "participant_index": 0
}
```

Response:

```json
{
  "id": "814c9637-5f4a-4633-84d2-f86c7fa62a48",
  "message_id": "1a7b9c3d-2e4f-4a6b-8c1d-5e9f0a2b3c44",
  "dialog_id": "9f4c8d2a-3b6e-4c1f-9a27-0e7d6b5c2a11",
  "participant_index": 0,
  "is_bot_probability": 0.25
}
```

### `POST /get_message`

Request:

```json
{
  "dialog_id": "9f4c8d2a-3b6e-4c1f-9a27-0e7d6b5c2a11",
  "last_msg_text": "Hello",
  "last_message_id": "1a7b9c3d-2e4f-4a6b-8c1d-5e9f0a2b3c44"
}
```

Response:

```json
{
  "new_msg_text": "Hello! How can I help?",
  "dialog_id": "9f4c8d2a-3b6e-4c1f-9a27-0e7d6b5c2a11"
}
```

## Local Python tests

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

## Notes

- No API keys, tokens, or secrets are required for this local setup.
- `.env` files are ignored by Git.
- The architecture follows the service-boundary idea from
  [Harbour Session 12](https://github.com/Mirckos/Harbour-Session-12), adapted
  to this quick-start repository.
