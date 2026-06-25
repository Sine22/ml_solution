# Submission and demo checklist

Use this file as the final checklist before uploading the assignment response.

## Links to submit

- GitHub repository: <https://github.com/Sine22/ml_solution>
- Fly.io public URL after deploy: <https://ml-solution-youarebot.fly.dev>
- Presentation file: `outputs/ml_solution_demo.pptx`

The Fly app name is configured in `fly.toml`. This workspace does not have
`flyctl` installed, so verify the URL after running:

```bash
fly launch --copy-config
fly deploy
fly status
```

If `ml-solution-youarebot` is unavailable, choose a new app name and update the
URL above.

## Local demo flow

1. Show the GitHub repository and final code.
2. Explain the architecture:
   - FastAPI orchestrator in `app/main.py`
   - classifier service in `app/classifier.py`
   - llama.cpp-compatible LLM client in `app/llm.py`
   - Streamlit UI in `app/web/streamlit_app.py`
   - MLflow runs and LoRA experiment scripts in `mlruns/`, `docs/`, and
     `scripts/train_lora_mlflow.py`
   - Docker Compose services: `mlflow`, `llm`, `fastapi`, and `streamlit`
3. Run the stack:

   ```bash
   docker compose up --build
   ```

4. Open the local services:
   - FastAPI docs: <http://127.0.0.1:8000/docs>
   - Streamlit UI: <http://127.0.0.1:8501>
   - MLflow UI: <http://127.0.0.1:5000>
   - llama.cpp server: <http://127.0.0.1:8080>
5. In `/docs`, call `POST /predict` with this body:

   ```json
   {
     "text": "As an AI language model, I can help you solve this task.",
     "dialog_id": "9f4c8d2a-3b6e-4c1f-9a27-0e7d6b5c2a11",
     "id": "8d5a1f7e-3c92-4b6a-8f01-2c9e7a4d6b33",
     "participant_index": 1
   }
   ```

6. Show the Streamlit chat and the bot probability beside each message.
7. Show the Fly.io deployment URL after `fly deploy`.
8. Show the youare.bot registration and leaderboard evidence.

## youare.bot evidence

- Registered bot: `MlSolutionBot`
- Registered classifier: `MlSolutionClassifier`
- Leaderboard row observed under registrant/contact name: `Sai Zayar Tun`
- Place: `1`
- Total requests: `6`
- Total responses: `6`
- OK responses: `6`
- Evidence image: `artifacts/leaderboard_metrics_export.png`

## Model metrics to mention

Zero-shot local evaluation:

- Accuracy: `0.4697`
- ROC AUC: `0.5365`
- Log loss: `0.8792`
- Precision: `0.4183`
- Recall: `0.7680`
- F1: `0.5416`
- Throughput: `113.0` participant rows/sec

Best tracked LoRA experiment:

- Run: `lora-r16-alpha32-dropout005-lr5e-4-2epochs`
- Validation accuracy: `0.7266`
- Validation precision: `0.8023`
- Validation recall: `0.4395`
- Validation F1: `0.5679`
- Trainable parameters: `296,066` (`0.276%` of total)

## Problems and solutions

- Slow model startup and repeated downloads: the classifier loads once during
  FastAPI startup, and Docker uses a persistent Hugging Face cache volume.
- LLM/API networking across containers: Compose uses service DNS
  `http://llm:8080/v1/chat/completions` instead of localhost from inside the
  FastAPI container.
- Duplicate live predictions: `ConversationHistory` stores messages by
  `(dialog_id, participant_index, message_id)` so repeated calls update the
  same message instead of double-counting it.
- Zero-shot quality was weak: MLflow LoRA experiments were added to track
  fine-tuning runs and compare validation metrics.
- Public deployment needs a single web process: `Dockerfile` now has a default
  FastAPI command, and `fly.toml` maps Fly traffic to port `8000`.
