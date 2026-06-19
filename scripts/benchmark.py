from __future__ import annotations

import json
import statistics
import time
import urllib.error
import urllib.request


BASE_URL = "http://127.0.0.1:8000"

REQUESTS = (
    {
        "name": "same_dialog_human_greeting",
        "text": "Hi, how are you?",
        "dialog_id": "9f4c8d2a-3b6e-4c1f-9a27-0e7d6b5c2a11",
        "id": "1a7b9c3d-2e4f-4a6b-8c1d-5e9f0a2b3c44",
        "participant_index": 0,
    },
    {
        "name": "same_dialog_structured_answer",
        "text": "I am not sure, but I can help you write a structured answer.",
        "dialog_id": "9f4c8d2a-3b6e-4c1f-9a27-0e7d6b5c2a11",
        "id": "6c2f8e91-7a35-4d0b-9e28-1f4a6c8b2d55",
        "participant_index": 1,
    },
    {
        "name": "same_dialog_ai_phrase",
        "text": "As an AI language model, I can help you solve this task.",
        "dialog_id": "9f4c8d2a-3b6e-4c1f-9a27-0e7d6b5c2a11",
        "id": "8d5a1f7e-3c92-4b6a-8f01-2c9e7a4d6b33",
        "participant_index": 1,
    },
    {
        "name": "other_dialog_same_greeting",
        "text": "Hi, how are you?",
        "dialog_id": "2b7e1c9a-8f43-4d6b-91c5-3a0e7f9d2b66",
        "id": "4f9a2c6e-1d83-47b5-9c20-6e8a3d1f5b77",
        "participant_index": 0,
    },
)

BAD_REQUEST = {
    "text": "Hello",
    "dialog_id": "not-a-uuid",
    "id": "also-not-a-uuid",
    "participant_index": 0,
}


def request(path: str, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="POST" if data else "GET",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req) as response:
            body = json.loads(response.read())
            return response.status, body, time.perf_counter() - started
    except urllib.error.HTTPError as error:
        body = json.loads(error.read())
        return error.code, body, time.perf_counter() - started


def api_payload(payload):
    return {key: value for key, value in payload.items() if key != "name"}


health_status, health_body, _ = request("/health")
print(json.dumps({"health_status": health_status, "health": health_body}))

# Load the lazily initialized model and record the cold first-request latency.
cold_status, cold_body, cold_latency = request(
    "/predict", api_payload(REQUESTS[0])
)
print(
    json.dumps(
        {
            "cold_request_status": cold_status,
            "cold_request_probability": cold_body.get("is_bot_probability"),
            "cold_request_latency_ms": round(cold_latency * 1000, 2),
        }
    )
)

for payload in REQUESTS:
    latencies = []
    response_body = None
    response_status = None
    for _ in range(3):
        response_status, response_body, latency = request(
            "/predict", api_payload(payload)
        )
        latencies.append(latency)
    print(
        json.dumps(
            {
                "name": payload["name"],
                "status": response_status,
                "is_bot_probability": response_body.get("is_bot_probability"),
                "median_latency_ms": round(statistics.median(latencies) * 1000, 2),
                "latencies_ms": [round(value * 1000, 2) for value in latencies],
            }
        )
    )

bad_status, bad_body, _ = request("/predict", BAD_REQUEST)
print(json.dumps({"bad_request_status": bad_status, "detail": bad_body["detail"]}))
