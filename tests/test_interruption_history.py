from types import SimpleNamespace

from helpers.log import Log
from usr.plugins.llm_transport.helpers.llm_result import result_from_metadata
from usr.plugins.unified_voice.helpers import interruption_history


class FakeHistory:
    def __init__(self, messages):
        self.messages = list(messages)

    def all_messages(self):
        return list(self.messages)


class FakeAgent:
    def __init__(self, messages):
        self.history = FakeHistory(messages)

    def parse_prompt(self, _name, *, message):
        return message

    def hist_add_message(self, ai, content, id="", metadata=None):
        message = SimpleNamespace(
            id=id or f"event-{len(self.history.messages)}",
            ai=ai,
            content=content,
            metadata=metadata or {},
            tokens=0,
        )
        self.history.messages.append(message)
        return message


def test_interruption_truncates_assistant_and_preserves_reasoning(monkeypatch):
    message = SimpleNamespace(
        id="assistant-1",
        ai=True,
        content="The migration is ready and has already started.",
        tokens=20,
        metadata={
            "responses": {
                "response": "",
                "reasoning": "",
                "output_items": [
                    {
                        "type": "reasoning",
                        "summary": [{"type": "summary_text", "text": "Check safety first."}],
                    },
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "The migration is ready and has already started.",
                            }
                        ],
                    },
                ],
            }
        },
    )
    agent = FakeAgent([message])
    log = Log()
    log_item = log.log(
        type="response",
        content="The migration is ready and has already started.",
        id="assistant-1",
    )
    context = SimpleNamespace(agent0=agent, log=log)
    monkeypatch.setattr(interruption_history, "_persist_context", lambda _context: None)

    event = interruption_history.preserve_interruption(
        context,
        [
            {
                "key": "turn-1",
                "response": "The migration is ready and has already started.",
                "reasoning": "Check safety first.",
                "stream_complete": True,
                "history_id": "assistant-1",
                "log_no": log_item.no,
            }
        ],
        {"turn-1": "The migration is ready"},
        [
            {
                "turn_key": "turn-1",
                "heard_text": "The migration is ready",
                "alignment_method": "pcm_asr_alignment",
            }
        ],
        phase="playback",
    )

    assert message.content == "The migration is ready"
    output_items = message.metadata["responses"]["output_items"]
    assert output_items[0]["type"] == "reasoning"
    assert output_items[1]["content"][0]["text"] == "The migration is ready"
    assert message.metadata["responses"]["finish_reason"] == "interrupted"
    replay = result_from_metadata(message.metadata)
    assert replay is not None
    assert replay.response == "The migration is ready"
    assert "already started" not in replay.response
    assert "Check safety first." in replay.reasoning
    assert log_item.content == "The migration is ready"
    assert log_item.kvps["interrupted"] is True

    boundary = agent.history.messages[-1]
    assert boundary.ai is False
    assert boundary.content["type"] == "framework_notification"
    assert boundary.content["last_heard_word"] == "ready"
    assert boundary.content["generated_text"].endswith("already started.")
    assert boundary.content["reasoning"] == "Check safety first."
    assert "exact source-word prefix" in boundary.content["notification"]
    assert event == boundary.content


def test_reasoning_only_interruption_creates_empty_assistant_boundary(monkeypatch):
    agent = FakeAgent([])
    context = SimpleNamespace(agent0=agent, log=Log())
    monkeypatch.setattr(interruption_history, "_persist_context", lambda _context: None)

    event = interruption_history.preserve_interruption(
        context,
        [
            {
                "key": "turn-1",
                "response": "",
                "reasoning": "Investigating the migration lock.",
                "stream_complete": False,
                "history_id": "",
                "log_no": None,
            }
        ],
        {},
        [],
        phase="reasoning",
    )

    assert agent.history.messages[0].ai is True
    assert agent.history.messages[0].content == ""
    assert agent.history.messages[1].content["type"] == "framework_notification"
    assert "Investigating the migration lock." in event["notification"]
    assert "No assistant response audio was delivered" in event["notification"]


def test_multiple_assistant_rows_keep_only_each_rows_delivered_prefix(monkeypatch):
    first = SimpleNamespace(id="a1", ai=True, content="First update complete.", metadata={}, tokens=3)
    second = SimpleNamespace(id="a2", ai=True, content="Second update was not heard.", metadata={}, tokens=5)
    agent = FakeAgent([first, second])
    log = Log()
    first_log = log.log(type="response", content=first.content, id="a1")
    second_log = log.log(type="response", content=second.content, id="a2")
    context = SimpleNamespace(agent0=agent, log=log)
    monkeypatch.setattr(interruption_history, "_persist_context", lambda _context: None)

    interruption_history.preserve_interruption(
        context,
        [
            {"key": "t1", "response": first.content, "reasoning": "R1", "history_id": "a1", "log_no": first_log.no, "stream_complete": True},
            {"key": "t2", "response": second.content, "reasoning": "R2", "history_id": "a2", "log_no": second_log.no, "stream_complete": True},
        ],
        {"t1": "First update complete."},
        [],
        phase="playback",
    )

    assert first.content == "First update complete."
    assert second.content == ""
    assert first_log.content == "First update complete."
    assert second_log.content == ""
