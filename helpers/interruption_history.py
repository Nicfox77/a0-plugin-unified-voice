"""Durably reconcile a live-call interruption with canonical chat history."""

from __future__ import annotations

import copy
from typing import Any


def _message_value(message: Any, key: str, default: Any = None) -> Any:
    if isinstance(message, dict):
        return message.get(key, default)
    return getattr(message, key, default)


def _replace_message_output(items: Any, heard_text: str) -> list[dict[str, Any]]:
    if not isinstance(items, list):
        return []
    output: list[dict[str, Any]] = []
    for raw in items:
        if not isinstance(raw, dict):
            continue
        item = copy.deepcopy(raw)
        if item.get("type") == "message":
            if not heard_text:
                continue
            item["role"] = "assistant"
            item["content"] = [{"type": "output_text", "text": heard_text}]
        output.append(item)
    return output


def _truncate_metadata(
    metadata: Any,
    heard_text: str,
    audit: dict[str, Any],
) -> dict[str, Any]:
    result = copy.deepcopy(metadata) if isinstance(metadata, dict) else {}
    responses = result.get("responses")
    if isinstance(responses, dict):
        responses["response"] = ""
        responses["output_items"] = _replace_message_output(
            responses.get("output_items"), heard_text
        )
        responses["finish_reason"] = "interrupted"
        result["responses"] = responses
    result["voice_interruption"] = copy.deepcopy(audit)
    return result


def _event_notification(heard_text: str, reasoning: str, phase: str) -> str:
    if heard_text:
        heard = (
            "The assistant audio actually delivered to the user ended after this "
            f'exact source-word prefix: "{heard_text}".'
        )
    else:
        heard = "No assistant response audio was delivered to the user."
    reasoning_text = reasoning.strip() or "No reasoning text had streamed before interruption."
    return (
        f"Live voice interruption boundary (phase: {phase}). The user interrupted "
        "the assistant. "
        f"{heard} Any generated response text after that boundary was not heard and "
        "has been removed from the conversational assistant messages. Preserve this "
        "distinction when answering the user's next utterance.\n\n"
        "Preserved reasoning from the interrupted work:\n"
        f"{reasoning_text}"
    )


def preserve_interruption(
    context: Any,
    turns: list[dict[str, Any]],
    heard_by_turn: dict[str, str],
    evidence: list[dict[str, Any]],
    *,
    phase: str,
) -> dict[str, Any]:
    """Truncate assistant rows and append a permanent framework boundary."""

    agent = getattr(context, "agent0", None)
    if agent is None:
        return {}
    all_messages = list(agent.history.all_messages())
    by_id = {
        str(_message_value(message, "id", "") or ""): message
        for message in all_messages
        if _message_value(message, "id", "")
    }
    reasoning_parts: list[str] = []
    generated_parts: list[str] = []
    heard_parts: list[str] = []
    repaired_ids: list[str] = []

    for turn in turns:
        key = str(turn.get("key") or "")
        reasoning = str(turn.get("reasoning") or "").strip()
        generated = str(turn.get("response") or "").strip()
        heard = str(heard_by_turn.get(key) or "").strip()
        if reasoning:
            reasoning_parts.append(reasoning)
        if generated:
            generated_parts.append(generated)
        if heard:
            heard_parts.append(heard)
        if not (reasoning or generated or heard):
            continue

        audit = {
            "interrupted": True,
            "phase": phase,
            "turn_key": key,
            "generated_text": generated,
            "heard_text": heard,
            "reasoning": reasoning,
            "stream_complete": bool(turn.get("stream_complete")),
        }
        message_id = str(turn.get("history_id") or "")
        message = by_id.get(message_id)
        rendered = agent.parse_prompt("fw.ai_response.md", message=heard)
        if message is None:
            message = agent.hist_add_message(
                True,
                content=rendered,
                id=message_id,
                metadata={"voice_interruption": audit},
            )
            message_id = str(getattr(message, "id", "") or "")
            by_id[message_id] = message
        else:
            message.content = rendered
            message.tokens = 0
            message.metadata = _truncate_metadata(
                getattr(message, "metadata", {}), heard, audit
            )
        repaired_ids.append(message_id)

        log_item = None
        log_no = turn.get("log_no")
        with context.log._lock:
            if isinstance(log_no, int) and 0 <= log_no < len(context.log.logs):
                log_item = context.log.logs[log_no]
            if log_item is None and message_id:
                log_item = next(
                    (item for item in reversed(context.log.logs) if item.id == message_id),
                    None,
                )
        if log_item is not None:
            log_item.update(
                type="response",
                heading="",
                content=heard,
                update_progress="none",
                finished=True,
                interrupted=True,
            )
            if message_id and not log_item.id:
                log_item.update(id=message_id)

    heard_text = " ".join(heard_parts).strip()
    reasoning_text = "\n\n".join(reasoning_parts).strip()
    generated_text = "\n\n".join(generated_parts).strip()
    notification = _event_notification(heard_text, reasoning_text, phase)
    event_content = {
        "type": "framework_notification",
        "notification": notification,
        "notification_type": "voice_interruption",
        "phase": phase,
        "heard_text": heard_text,
        "last_heard_word": heard_text.split()[-1] if heard_text else "",
        "generated_text": generated_text,
        "reasoning": reasoning_text,
        "delivery_evidence": copy.deepcopy(evidence),
        "assistant_message_ids": repaired_ids,
    }
    event = agent.hist_add_message(
        False,
        content=event_content,
        metadata={"framework_generated": True, "voice_interruption": True},
    )
    context.log.log(
        type="info",
        heading="icon://record_voice_overlap Voice response interrupted",
        content=(
            f'Audio delivered through: "{heard_text}"'
            if heard_text
            else "Interrupted before any assistant audio was delivered."
        ),
        kvps={
            "finished": True,
            "interrupted": True,
            "phase": phase,
            "last_heard_word": event_content["last_heard_word"],
        },
        update_progress="none",
        id=getattr(event, "id", None),
    )
    _persist_context(context)
    return event_content


def _persist_context(context: Any) -> None:
    from helpers.persist_chat import save_tmp_chat

    save_tmp_chat(context)
    try:
        from usr.plugins.chat_history.helpers.authoritative import (
            capture_context,
            capture_enabled,
        )

        if capture_enabled():
            capture_context(context)
    except ImportError:
        pass
