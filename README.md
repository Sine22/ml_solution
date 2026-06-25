# LLM chat with zero-shot bot classification

This project upgrades the
[youare.bot quickstart bot](https://github.com/open-cu/youarebot-quickstart)
with a multilingual Hugging Face zero-shot classifier and a Streamlit chat
interface.

Every user message is sent to `/predict` immediately. The FastAPI bot endpoint
then forwards the same prompt to a llama.cpp LLM server, and the assistant
message is classified too. Both probabilities appear beside their messages.

## Features

- FastAPI loads a zero-shot NLI model during application startup.
- `POST /get_message` preserves the official bot contract and returns an LLM
  answer.
- `POST /predict` preserves the official classifier contract.
- Live inference keeps bounded, in-memory history per dialog participant.
- Streamlit keeps the dialog ID, message history, probabilities, latency, and
  running metrics in `st.session_state`.
- Each user/assistant pair is treated as a repeated measurement:
  - both message probabilities remain visible;
  - the paired mean averages the two predictions once per turn;
  - pair disagreement measures classifier repeatability;
  - duplicate text is not treated as two independent samples in the turn-level
    metric.

## Submission package

- GitHub repository: <https://github.com/Sine22/ml_solution>
- Fly.io URL after deployment: <https://ml-solution-youarebot.fly.dev>
- Demo checklist: [docs/SUBMISSION.md](docs/SUBMISSION.md)
- Presentation deck: `outputs/ml_solution_demo.pptx`

The Fly URL is configured by `fly.toml`. Verify it after `fly deploy`; if the
app name is unavailable, choose a new Fly app name and update the URL.

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The default model is a lightweight multilingual NLI checkpoint:

```text
MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli
```

It compares the explicit hypotheses `This speaker is human.` and
`This speaker is a bot.`, then normalizes their entailment scores into
`is_bot_probability`.

Override it with another compatible zero-shot NLI model:

```bash
MODEL_NAME=facebook/bart-large-mnli \
  ./scripts/run_local.sh
```

The hypotheses can also be configured:

```bash
HUMAN_HYPOTHESIS="This participant is a human." \
BOT_HYPOTHESIS="This participant is an AI bot." \
  ./scripts/run_local.sh
```

## Kaggle evaluation

Download the five competition files from
[You Are Bot! v2.0](https://www.kaggle.com/competitions/you-are-bot-2/data)
after signing in and accepting its rules. Put them under:

```text
data/you-are-bot-2/
```

The evaluator builds one row per `(dialog_id, participant_index)`, concatenates
only that participant's messages, and calculates accuracy, ROC AUC, log loss,
precision, recall, F1, and inference latency:

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python scripts/evaluate_zero_shot.py
```

For a quick smoke test:

```bash
.venv/bin/python scripts/evaluate_zero_shot.py --limit 32 --batch-size 8
```

Results are written to `artifacts/zero-shot-evaluation/`.
The measured quality and error analysis are summarized in
[HOMEWORK.md](HOMEWORK.md).

## MLflow LoRA experiments

The LoRA fine-tuning homework uses the same participant-level bot/human
dataset table as the zero-shot evaluator. It fine-tunes a PEFT LoRA adapter on
top of:

```text
MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli
```

Install the MLflow/LoRA dependencies and start MLflow:

```bash
.venv/bin/python -m pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/mlflow server \
  --backend-store-uri ./mlruns \
  --default-artifact-root ./mlruns \
  --host 127.0.0.1 \
  --port 5000
```

In a second shell, run the experiment sweep:

```bash
./scripts/run_lora_experiments.sh
```

Open the run comparison UI at <http://127.0.0.1:5000>. The committed
`mlruns/` file store contains the generated LoRA runs, so the UI can also be
opened directly from this checkout.

Each MLflow run logs:

- base model name;
- LoRA rank, alpha, dropout, and target modules;
- learning rate, batch size, epoch count, max length, and data split sizes;
- validation loss, accuracy, precision, recall, and F1;
- PEFT adapter weights under `lora_adapter/`;
- validation predictions, `run_summary.json`, and a short run note.

## Run with Docker Compose

The compose stack starts MLflow, a llama.cpp server, the FastAPI backend, and
the Streamlit chat UI:

```bash
docker compose up --build
```

Open:

- Streamlit: <http://127.0.0.1:8501>
- FastAPI docs: <http://127.0.0.1:8000/docs>
- MLflow UI: <http://127.0.0.1:5000>
- llama.cpp server: <http://127.0.0.1:8080>

The LLM service uses `Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M` by default and
caches the downloaded GGUF model in a Docker volume after the first run.

## Deploy FastAPI to Fly.io

The repository includes `fly.toml` for a single FastAPI web process:

```bash
fly launch --copy-config
fly deploy
fly status
```

After deployment, open:

- Public API: <https://ml-solution-youarebot.fly.dev>
- Public FastAPI docs: <https://ml-solution-youarebot.fly.dev/docs>

If the configured app name is already taken, pick another Fly app name and use
the matching `https://<app-name>.fly.dev` URL in the submission.

## Run the API and chat locally

For non-Docker local runs, start a llama.cpp-compatible OpenAI chat endpoint on
`http://127.0.0.1:8080/v1/chat/completions` first, or override `LLM_API_URL`.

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
  "new_msg_text": "Hello! How can I help?",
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

The completed evaluation observations are recorded in [HOMEWORK.md](HOMEWORK.md).

## References

- [Official quickstart echo bot](https://github.com/open-cu/youarebot-quickstart)
- [Official baseline classifier](https://github.com/open-cu/youarebot-classifier)
- [Streamlit and Gradio examples](https://github.com/Mirckos/Harbour-Session-7)
