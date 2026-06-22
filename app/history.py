from __future__ import annotations

import threading
from collections import OrderedDict
from uuid import UUID


HistoryKey = tuple[UUID, int]


class ConversationHistory:
    """Small in-memory history for participant-level live inference."""

    def __init__(
        self,
        max_participants: int = 4096,
        max_messages_per_participant: int = 64,
    ) -> None:
        self.max_participants = max_participants
        self.max_messages_per_participant = max_messages_per_participant
        self._messages: OrderedDict[
            HistoryKey,
            OrderedDict[UUID, str],
        ] = OrderedDict()
        self._lock = threading.Lock()

    def append_and_render(
        self,
        dialog_id: UUID,
        participant_index: int,
        message_id: UUID,
        text: str,
    ) -> str:
        key = (dialog_id, participant_index)
        with self._lock:
            participant_messages = self._messages.setdefault(key, OrderedDict())
            participant_messages[message_id] = text
            participant_messages.move_to_end(message_id)

            while len(participant_messages) > self.max_messages_per_participant:
                participant_messages.popitem(last=False)

            self._messages.move_to_end(key)
            while len(self._messages) > self.max_participants:
                self._messages.popitem(last=False)

            return "\n".join(participant_messages.values())
