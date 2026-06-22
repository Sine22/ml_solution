#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

API_HOST="${API_HOST:-127.0.0.1}"
API_PORT="${API_PORT:-8000}"
STREAMLIT_HOST="${STREAMLIT_HOST:-127.0.0.1}"
STREAMLIT_PORT="${STREAMLIT_PORT:-8501}"

.venv/bin/uvicorn app.main:app \
  --host "$API_HOST" \
  --port "$API_PORT" &
API_PID=$!

cleanup() {
  kill "$API_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

for _ in $(seq 1 120); do
  if curl -fsS "http://$API_HOST:$API_PORT/health" >/dev/null; then
    break
  fi
  if ! kill -0 "$API_PID" 2>/dev/null; then
    wait "$API_PID"
    exit 1
  fi
  sleep 1
done

curl -fsS "http://$API_HOST:$API_PORT/health" >/dev/null

API_URL="http://$API_HOST:$API_PORT" \
  .venv/bin/streamlit run app/web/streamlit_app.py \
  --server.address "$STREAMLIT_HOST" \
  --server.port "$STREAMLIT_PORT"
