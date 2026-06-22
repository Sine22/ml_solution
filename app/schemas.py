from __future__ import annotations

from typing import Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictStr


class StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EchoRequest(StrictRequest):
    dialog_id: UUID
    last_msg_text: StrictStr
    last_message_id: Optional[UUID]


class EchoResponse(BaseModel):
    new_msg_text: StrictStr
    dialog_id: UUID


class PredictRequest(StrictRequest):
    text: str = Field(min_length=1)
    dialog_id: UUID
    id: UUID
    participant_index: int = Field(ge=0)


class PredictResponse(BaseModel):
    id: UUID
    message_id: UUID
    dialog_id: UUID
    participant_index: int = Field(ge=0)
    is_bot_probability: float = Field(
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
    )
