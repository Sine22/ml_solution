from __future__ import annotations

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any, Optional
from uuid import UUID, uuid4

import asyncpg
import httpx
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field


logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("ml_solution.orchestrator")


DEFAULT_CLASSIFIER_URL = "http://classifier:8000"
DEFAULT_REQUEST_TIMEOUT_SECONDS = 2.0
DEFAULT_DB_CONNECT_RETRIES = 30
DEFAULT_DB_CONNECT_SLEEP_SECONDS = 1.0


CREATE_PREDICTIONS_TABLE = """
CREATE TABLE IF NOT EXISTS predictions (
    id UUID PRIMARY KEY,
    message_id UUID NOT NULL,
    dialog_id UUID NOT NULL,
    participant_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    label TEXT NOT NULL,
    is_bot_probability DOUBLE PRECISION NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    latency_ms DOUBLE PRECISION NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    dialog_id: Optional[UUID] = None
    id: Optional[UUID] = None
    participant_index: int = Field(default=0, ge=0)


class ClassifierResponse(BaseModel):
    label: str
    is_bot_probability: float = Field(ge=0.0, le=1.0)
    model_name: str
    model_version: str


class PredictResponse(BaseModel):
    id: UUID
    message_id: UUID
    dialog_id: UUID
    participant_index: int
    label: str
    is_bot_probability: float = Field(ge=0.0, le=1.0)
    model_name: str
    model_version: str
    latency_ms: float = Field(ge=0.0)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def classifier_url() -> str:
    return os.getenv("CLASSIFIER_URL", DEFAULT_CLASSIFIER_URL).rstrip("/")


async def create_db_pool() -> Optional[asyncpg.Pool]:
    database_url = os.getenv("DATABASE_URL", "")
    if not database_url:
        return None

    retries = _env_int("DB_CONNECT_RETRIES", DEFAULT_DB_CONNECT_RETRIES)
    sleep_seconds = _env_float(
        "DB_CONNECT_SLEEP_SECONDS",
        DEFAULT_DB_CONNECT_SLEEP_SECONDS,
    )
    last_error: Optional[Exception] = None

    for attempt in range(1, retries + 1):
        try:
            pool = await asyncpg.create_pool(database_url, min_size=1, max_size=4)
            async with pool.acquire() as connection:
                await connection.execute(CREATE_PREDICTIONS_TABLE)
            return pool
        except (OSError, asyncpg.PostgresError) as exc:
            last_error = exc
            logger.info(
                "database_connect_attempt=%s status=retry error=%s",
                attempt,
                exc,
            )
            await asyncio.sleep(sleep_seconds)

    raise RuntimeError("database connection failed") from last_error


async def check_database(pool: Optional[asyncpg.Pool]) -> dict[str, str]:
    if pool is None:
        return {"status": "disabled"}

    try:
        async with pool.acquire() as connection:
            await connection.fetchval("SELECT 1")
    except (OSError, asyncpg.PostgresError) as exc:
        raise HTTPException(status_code=503, detail="database is not ready") from exc

    return {"status": "ready"}


@asynccontextmanager
async def lifespan(app_: FastAPI):
    timeout = _env_float(
        "REQUEST_TIMEOUT_SECONDS",
        DEFAULT_REQUEST_TIMEOUT_SECONDS,
    )
    app_.state.http = httpx.AsyncClient(timeout=timeout)
    app_.state.db = await create_db_pool()
    try:
        yield
    finally:
        await app_.state.http.aclose()
        if app_.state.db is not None:
            await app_.state.db.close()


app = FastAPI(
    title="ML Solution Orchestrator",
    description="Public API that calls an internal classifier and stores results.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready", tags=["system"])
async def ready() -> dict[str, Any]:
    try:
        response = await app.state.http.get(f"{classifier_url()}/ready")
        response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="classifier readiness timeout") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail="classifier is not ready") from exc

    return {
        "status": "ready",
        "classifier": response.json(),
        "database": await check_database(app.state.db),
    }


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
async def predict(request: PredictRequest) -> PredictResponse:
    started = time.perf_counter()
    prediction_id = uuid4()
    message_id = request.id or uuid4()
    dialog_id = request.dialog_id or uuid4()

    try:
        response = await app.state.http.post(
            f"{classifier_url()}/predict",
            json={"text": request.text},
        )
        response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="classifier timeout") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="classifier request failed") from exc

    try:
        classifier_prediction = ClassifierResponse.model_validate(response.json())
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="classifier returned invalid data") from exc

    prediction = PredictResponse(
        id=prediction_id,
        message_id=message_id,
        dialog_id=dialog_id,
        participant_index=request.participant_index,
        label=classifier_prediction.label,
        is_bot_probability=classifier_prediction.is_bot_probability,
        model_name=classifier_prediction.model_name,
        model_version=classifier_prediction.model_version,
        latency_ms=round((time.perf_counter() - started) * 1000, 3),
    )

    await store_prediction(app.state.db, request.text, prediction)

    logger.info(
        "prediction_id=%s label=%s probability=%.4f latency_ms=%.3f",
        prediction.id,
        prediction.label,
        prediction.is_bot_probability,
        prediction.latency_ms,
    )
    return prediction


async def store_prediction(
    pool: Optional[asyncpg.Pool],
    text: str,
    prediction: PredictResponse,
) -> None:
    if pool is None:
        return

    try:
        async with pool.acquire() as connection:
            await connection.execute(
                """
                INSERT INTO predictions (
                    id, message_id, dialog_id, participant_index, text, label,
                    is_bot_probability, model_name, model_version, latency_ms
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                """,
                prediction.id,
                prediction.message_id,
                prediction.dialog_id,
                prediction.participant_index,
                text,
                prediction.label,
                prediction.is_bot_probability,
                prediction.model_name,
                prediction.model_version,
                prediction.latency_ms,
            )
    except (OSError, asyncpg.PostgresError) as exc:
        raise HTTPException(status_code=503, detail="database write failed") from exc


@app.get("/predictions/recent", tags=["history"])
async def recent_predictions(limit: int = Query(default=5, ge=1, le=20)) -> dict[str, Any]:
    if app.state.db is None:
        return {"database": {"status": "disabled"}, "items": []}

    async with app.state.db.acquire() as connection:
        rows = await connection.fetch(
            """
            SELECT id, message_id, dialog_id, participant_index, text, label,
                   is_bot_probability, model_name, model_version, latency_ms,
                   created_at
            FROM predictions
            ORDER BY created_at DESC
            LIMIT $1
            """,
            limit,
        )

    return {
        "database": {"status": "ready"},
        "items": [
            {
                "id": str(row["id"]),
                "message_id": str(row["message_id"]),
                "dialog_id": str(row["dialog_id"]),
                "participant_index": row["participant_index"],
                "text": row["text"],
                "label": row["label"],
                "is_bot_probability": row["is_bot_probability"],
                "model_name": row["model_name"],
                "model_version": row["model_version"],
                "latency_ms": row["latency_ms"],
                "created_at": row["created_at"].isoformat(),
            }
            for row in rows
        ],
    }
