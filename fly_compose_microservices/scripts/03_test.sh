#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${1:-${BASE_URL:-}}"

if [[ -z "$BASE_URL" ]]; then
  if [[ -n "${COMPOSE_APP:-}" ]]; then
    BASE_URL="https://$COMPOSE_APP.fly.dev"
  else
    echo "Usage: ./scripts/03_test.sh https://<app>.fly.dev" >&2
    echo "Or set COMPOSE_APP / BASE_URL." >&2
    exit 1
  fi
fi

BASE_URL="${BASE_URL%/}"

wait_for_json() {
  local path="$1"
  local output_file
  output_file="$(mktemp)"

  for attempt in {1..45}; do
    if curl -fsS "$BASE_URL$path" > "$output_file"; then
      python3 -m json.tool < "$output_file"
      rm -f "$output_file"
      return 0
    fi

    echo "Waiting for $BASE_URL$path ($attempt/45)..." >&2
    sleep 2
  done

  rm -f "$output_file"
  echo "Service did not become ready: $BASE_URL$path" >&2
  return 1
}

wait_for_json "/health"
wait_for_json "/ready"

curl -fsS -X POST "$BASE_URL/predict" \
  -H "Content-Type: application/json" \
  -d '{"text":"Hello, I am an AI assistant and I can help with a structured answer."}' |
  python3 -m json.tool

curl -fsS "$BASE_URL/predictions/recent?limit=3" | python3 -m json.tool

