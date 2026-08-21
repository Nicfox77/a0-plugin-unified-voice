"""Shared response-stream routing for connected live calls."""
from __future__ import annotations

from typing import Any

from usr.plugins.unified_voice.helpers import session_registry


BUFFER_KEY = "_voice_gateway_tts_buffers"
FIRST_DONE_KEY = "_voice_gateway_tts_first_done"
GENERATION_KEY = "voice_gateway_generation"


def resolve(agent: Any, loop_data: Any = None) -> Any | None:
    context = getattr(agent, "context", None)
    if context is None:
        return None
    session = session_registry.get(context)
    if session is None:
        return None
    expected = (getattr(loop_data, "params_temporary", {}) or {}).get(GENERATION_KEY)
    current = getattr(context, "data", {}).get(GENERATION_KEY)
    if expected is not None and current is not None and expected != current:
        return None
    return session


def key(agent: Any) -> str:
    return str(getattr(getattr(agent, "context", None), "id", "default"))


def buffers(agent: Any) -> dict[str, str]:
    return agent.context.data.setdefault(BUFFER_KEY, {})


def first_done(agent: Any) -> dict[str, bool]:
    return agent.context.data.setdefault(FIRST_DONE_KEY, {})


def clear(agent: Any) -> str:
    session_key = key(agent)
    leftover = buffers(agent).pop(session_key, "")
    first_done(agent).pop(session_key, None)
    return leftover
