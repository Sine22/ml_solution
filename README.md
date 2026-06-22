# Echo chat with bot-probability classification

This project upgrades the
[youare.bot quickstart echo bot](https://github.com/open-cu/youarebot-quickstart)
with a Hugging Face text classifier and a Streamlit chat interface.

Every user message is sent to `/predict` immediately. The FastAPI echo endpoint
then returns the same text, and the echoed assistant message is classified too.
Both probabilities appear beside their messages.

## Features

- FastAPI loads the Hugging Face model during application startup.
- `POST /get_message` preserves the official echo-bot contract.
- `POST /predict` preserves the official classifier contract.
- Streamlit keeps the dialog ID, message history, probabilities, latency, and
  running metrics in `st.session_state`.
- Each user/echo pair is treated as a repeated measurement:
  - both message probabilities remain visible;
  - the paired mean averages the two predictions once per turn;
  - pair disagreement measures classifier repeatability;
  - duplicate text is not treated as two independent samples in the turn-level
    metric.

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The default model is:

```text
Hello-SimpleAI/chatgpt-detector-roberta
```

Override it with any compatible Hugging Face text-classification model:

```bash
MODEL_NAME=openai-community/roberta-base-openai-detector \
  ./scripts/run_local.sh
```

Set `BOT_LABEL` if the model's generated-text label cannot be detected from its
name:

```bash
BOT_LABEL=LABEL_1 ./scripts/run_local.sh
```

## Run the API and chat together

```bash
./scripts/run_local.sh
```

Open:

- Streamlit: <http://127.0.0.1:8501>
- FastAPI docs: <http://127.0.0.1:8000/docs>
- Health check: <http://127.0.0.1:8000/health>

To run the services separately:

```bash
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```bash
API_URL=http://127.0.0.1:8000 \
  .venv/bin/streamlit run app/web/streamlit_app.py
```

## API contracts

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
  "new_msg_text": "Hello",
  "dialog_id": "9f4c8d2a-3b6e-4c1f-9a27-0e7d6b5c2a11"
}
```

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

## Tests

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

The earlier model comparison and validation observations remain in
[HOMEWORK.md](HOMEWORK.md).

## References

- [Official quickstart echo bot](https://github.com/open-cu/youarebot-quickstart)
- [Official baseline classifier](https://github.com/open-cu/youarebot-classifier)
- [Streamlit and Gradio examples](https://github.com/Mirckos/Harbour-Session-7)
