from __future__ import annotations

import os
import time
from typing import Any
from uuid import uuid4

import requests
import streamlit as st


DEFAULT_API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
REQUEST_TIMEOUT_SECONDS = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "10"))


def empty_metrics() -> dict[str, float | int]:
    return {
        "classified_messages": 0,
        "classification_errors": 0,
        "probability_sum": 0.0,
        "latency_sum_ms": 0.0,
        "completed_turns": 0,
        "paired_probability_sum": 0.0,
        "pair_delta_sum": 0.0,
    }


def reset_chat() -> None:
    st.session_state.dialog_id = str(uuid4())
    st.session_state.messages = []
    st.session_state.metrics = empty_metrics()


def initialize_state() -> None:
    if "dialog_id" not in st.session_state:
        st.session_state.dialog_id = str(uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "metrics" not in st.session_state:
        st.session_state.metrics = empty_metrics()


def classify_message(
    api_url: str,
    *,
    text: str,
    message_id: str,
    participant_index: int,
) -> tuple[float | None, float | None, str | None]:
    payload = {
        "text": text,
        "dialog_id": st.session_state.dialog_id,
        "id": message_id,
        "participant_index": participant_index,
    }
    started = time.perf_counter()
    try:
        response = requests.post(
            f"{api_url}/predict",
            json=payload,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        probability = float(response.json()["is_bot_probability"])
        latency_ms = (time.perf_counter() - started) * 1_000
        return probability, latency_ms, None
    except (requests.RequestException, KeyError, TypeError, ValueError) as error:
        return None, None, str(error)


def get_bot_reply(api_url: str, text: str, message_id: str) -> str:
    response = requests.post(
        f"{api_url}/get_message",
        json={
            "dialog_id": st.session_state.dialog_id,
            "last_msg_text": text,
            "last_message_id": message_id,
        },
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return str(response.json()["new_msg_text"])


def record_classification(
    probability: float | None,
    latency_ms: float | None,
) -> None:
    metrics = st.session_state.metrics
    if probability is None:
        metrics["classification_errors"] += 1
        return

    metrics["classified_messages"] += 1
    metrics["probability_sum"] += probability
    metrics["latency_sum_ms"] += latency_ms or 0.0


def record_pair(
    user_probability: float | None,
    reply_probability: float | None,
) -> None:
    if user_probability is None or reply_probability is None:
        return

    metrics = st.session_state.metrics
    metrics["completed_turns"] += 1
    metrics["paired_probability_sum"] += (
        user_probability + reply_probability
    ) / 2
    metrics["pair_delta_sum"] += abs(user_probability - reply_probability)


def probability_label(probability: float | None) -> str:
    if probability is None:
        return "Bot probability unavailable"
    return f"Bot probability: {probability:.1%}"


def render_message(message: dict[str, Any]) -> None:
    with st.chat_message(message["role"]):
        content_column, probability_column = st.columns([4, 1])
        content_column.write(message["content"])
        probability_column.markdown(
            f"**{probability_label(message.get('probability'))}**"
        )
        if message.get("latency_ms") is not None:
            st.caption(f"Classification latency: {message['latency_ms']:.1f} ms")
        if message.get("error"):
            st.error(f"Classification failed: {message['error']}")


st.set_page_config(
    page_title="LLM Bot Classifier",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)
initialize_state()

st.title("LLM chat with bot-probability scoring")
st.caption(
    "Every user message and assistant reply are classified. "
    "The paired metric averages both measurements once per turn."
)

with st.sidebar:
    st.header("Connection")
    api_url = st.text_input("FastAPI URL", value=DEFAULT_API_URL).rstrip("/")
    st.text_input("Dialog ID", key="dialog_id", disabled=True)
    if st.button("Reset conversation", use_container_width=True):
        reset_chat()
        st.rerun()

    metrics = st.session_state.metrics
    classified = int(metrics["classified_messages"])
    turns = int(metrics["completed_turns"])
    average_probability = (
        float(metrics["probability_sum"]) / classified if classified else 0.0
    )
    paired_average = (
        float(metrics["paired_probability_sum"]) / turns if turns else 0.0
    )
    average_latency = (
        float(metrics["latency_sum_ms"]) / classified if classified else 0.0
    )
    average_pair_delta = (
        float(metrics["pair_delta_sum"]) / turns if turns else 0.0
    )

    st.header("Running metrics")
    st.metric("Messages classified", classified)
    st.metric("Completed reply pairs", turns)
    st.metric("Message mean", f"{average_probability:.1%}")
    st.metric("Paired mean", f"{paired_average:.1%}")
    st.metric("Pair disagreement", f"{average_pair_delta:.3%}")
    st.metric("Mean latency", f"{average_latency:.1f} ms")
    if metrics["classification_errors"]:
        st.warning(
            f"Classification errors: {metrics['classification_errors']}"
        )

if not st.session_state.messages:
    st.info("Send a message. The assistant will answer and score both messages.")

for stored_message in st.session_state.messages:
    render_message(stored_message)

if prompt := st.chat_input("Type a message"):
    user_id = str(uuid4())
    user_probability, user_latency, user_error = classify_message(
        api_url,
        text=prompt,
        message_id=user_id,
        participant_index=0,
    )
    record_classification(user_probability, user_latency)
    st.session_state.messages.append(
        {
            "id": user_id,
            "role": "user",
            "content": prompt,
            "participant_index": 0,
            "probability": user_probability,
            "latency_ms": user_latency,
            "error": user_error,
        }
    )

    try:
        bot_reply_text = get_bot_reply(api_url, prompt, user_id)
        bot_reply_id = str(uuid4())
        bot_reply_probability, bot_reply_latency, bot_reply_error = (
            classify_message(
                api_url,
                text=bot_reply_text,
                message_id=bot_reply_id,
                participant_index=1,
            )
        )
        record_classification(bot_reply_probability, bot_reply_latency)
        record_pair(user_probability, bot_reply_probability)
        st.session_state.messages.append(
            {
                "id": bot_reply_id,
                "role": "assistant",
                "content": bot_reply_text,
                "participant_index": 1,
                "probability": bot_reply_probability,
                "latency_ms": bot_reply_latency,
                "error": bot_reply_error,
            }
        )
    except (requests.RequestException, KeyError, TypeError, ValueError) as error:
        st.session_state.messages.append(
            {
                "id": str(uuid4()),
                "role": "assistant",
                "content": "The bot service is unavailable.",
                "participant_index": 1,
                "probability": None,
                "latency_ms": None,
                "error": str(error),
            }
        )

    st.rerun()
