from __future__ import annotations

import os
from typing import Any

import requests


DEFAULT_LLM_API_URL = "http://127.0.0.1:11434/v1/chat/completions"
DEFAULT_LLM_MODEL = "qwen2.5-0.5b-instruct"
DEFAULT_SYSTEM_PROMPT = "You are a helpful chat bot. Answer briefly and naturally."


class LLMError(RuntimeError):
    pass


def generate_llm_reply(prompt: str) -> str:
    payload = {
        "model": os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL),
        "messages": [
            {
                "role": "system",
                "content": os.getenv("LLM_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": _float_from_environment("LLM_TEMPERATURE", 0.7),
        "max_tokens": _int_from_environment("LLM_MAX_TOKENS", 256),
        "stream": False,
    }

    try:
        response = requests.post(
            os.getenv("LLM_API_URL", DEFAULT_LLM_API_URL),
            json=payload,
            timeout=_float_from_environment("LLM_TIMEOUT_SECONDS", 120.0),
        )
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as error:
        raise LLMError(f"LLM request failed: {error}") from error
    except ValueError as error:
        raise LLMError("LLM returned invalid JSON") from error

    reply = _extract_reply(data)
    if not reply:
        raise LLMError("LLM returned an empty reply")
    return reply


def _extract_reply(data: dict[str, Any]) -> str:
    try:
        choice = data["choices"][0]
    except (KeyError, IndexError, TypeError) as error:
        raise LLMError("LLM response did not include choices") from error

    message = choice.get("message")
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()

    text = choice.get("text")
    if isinstance(text, str):
        return text.strip()

    raise LLMError("LLM response did not include message content")


def _float_from_environment(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _int_from_environment(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default
