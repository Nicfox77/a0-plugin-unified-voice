from types import SimpleNamespace

from usr.plugins.unified_voice.helpers import conversation


def test_deliver_transcript_logs_and_dispatches_with_same_id(monkeypatch):
    logged = []
    delivered = []
    context = SimpleNamespace(communicate=lambda message: delivered.append(message))

    monkeypatch.setattr(
        "helpers.message_queue.log_user_message",
        lambda context, text, attachments, message_id=None, source="": logged.append(
            (context, text, attachments, message_id, source)
        ),
    )

    message = conversation.deliver_transcript(context, "  hello from voice  ")

    assert message is delivered[0]
    assert message.message == "hello from voice"
    assert message.id.startswith("voice-call:")
    assert logged == [
        (context, "hello from voice", [], message.id, " (voice call)")
    ]
