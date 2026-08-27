"""Deliver live-call transcripts through Agent Zero's normal user-message path."""

from __future__ import annotations

import uuid
from typing import Any


def deliver_transcript(context: Any, transcript: str) -> Any:
    """Log and dispatch one committed voice transcript with a shared ID."""

    from agent import UserMessage
    from helpers import message_queue

    text = str(transcript or "").strip()
    if not text:
        return None

    message_id = f"voice-call:{uuid.uuid4()}"
    message = UserMessage(
        message=text,
        attachments=[],
        system_message=[],
        id=message_id,
    )
    message_queue.log_user_message(
        context,
        text,
        [],
        message_id=message_id,
        source=" (voice call)",
    )
    context.communicate(message)
    return message
