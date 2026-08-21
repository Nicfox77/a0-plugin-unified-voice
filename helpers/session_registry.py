"""Thread-safe lookup of live call sessions by Agent Zero context id."""
from __future__ import annotations

import threading
import weakref
from typing import Any


_lock = threading.RLock()
_sessions: dict[str, weakref.ReferenceType[Any]] = {}


def context_id(value: Any) -> str:
    context = getattr(value, "context", value)
    return str(getattr(context, "id", "") or "").strip()


def register(session: Any) -> str:
    key = context_id(session)
    if not key:
        return ""
    with _lock:
        previous = _sessions.get(key)
        active = previous() if previous else None
        if active is not None and active is not session:
            active.superseded = True
        _sessions[key] = weakref.ref(session)
    return key


def unregister(session: Any) -> None:
    key = context_id(session)
    if not key:
        return
    with _lock:
        current = _sessions.get(key)
        if current is not None and current() is session:
            _sessions.pop(key, None)


def get(value: Any) -> Any | None:
    key = context_id(value)
    if not key:
        return None
    with _lock:
        reference = _sessions.get(key)
        session = reference() if reference else None
        if session is None or getattr(session, "closed", False):
            _sessions.pop(key, None)
            return None
        return session


def snapshot() -> dict[str, Any]:
    with _lock:
        return {
            key: session
            for key, reference in list(_sessions.items())
            if (session := reference()) is not None and not getattr(session, "closed", False)
        }
