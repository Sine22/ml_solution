#!/usr/bin/env sh
set -eu

backend_store_uri="${MLFLOW_BACKEND_STORE_URI:-sqlite:////mlflow/mlflow.db}"
artifacts_destination="${MLFLOW_ARTIFACTS_DESTINATION:-/mlflow/artifacts}"

mlflow server \
  --backend-store-uri "$backend_store_uri" \
  --serve-artifacts \
  --artifacts-destination "$artifacts_destination" \
  --host 0.0.0.0 \
  --port 5000 &
server_pid="$!"

cleanup() {
  kill "$server_pid" 2>/dev/null || true
}
trap cleanup INT TERM

python - <<'PY'
import sys
import time
import urllib.error
import urllib.request

url = "http://127.0.0.1:5000/health"
for _ in range(120):
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            if response.status < 500:
                sys.exit(0)
    except (urllib.error.URLError, TimeoutError):
        time.sleep(1)

print("Timed out waiting for MLflow", file=sys.stderr)
sys.exit(1)
PY

MLFLOW_TRACKING_URI=http://127.0.0.1:5000 python scripts/bootstrap_mlflow.py

wait "$server_pid"
