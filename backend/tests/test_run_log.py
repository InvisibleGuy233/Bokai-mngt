import json
from pathlib import Path

import pytest

from bokai_agent.run_log import LogWriteError, RunLogger


def read_events(logger):
    return [
        json.loads(line)
        for line in logger.events_path.read_text(encoding="utf-8").splitlines()
    ]


# T04 / AC05: independent runs have independent files, identifiers, and sequences.
def test_run_isolation(tmp_path):
    first = RunLogger(tmp_path)
    second = RunLogger(tmp_path)
    for logger in (first, second):
        logger.emit("run.started", user_input="问" * 120)
        logger.emit("run.completed", answer="答" * 320, duration_ms=15, status="completed")

    assert first.run_id != second.run_id
    for logger in (first, second):
        events = read_events(logger)
        assert [event["seq"] for event in events] == [1, 2]
        assert all(event["run_id"] == logger.run_id and event["ts"] for event in events)
        assert events[0]["user_input"] == "问" * 120
        assert events[1]["answer"] == "答" * 320

        summary = logger.log_path.read_text(encoding="utf-8")
        assert logger.run_id in summary
        assert "问" * 99 + "…" in summary
        assert "答" * 299 + "…" in summary
        assert "问" * 101 not in summary
        assert "答" * 301 not in summary
        assert "答复字符数=320" in summary
        assert "15" in summary


# T05 / AC05: redact the known key everywhere and omit nested authentication headers.
def test_redaction(tmp_path):
    secret = "local-test-secret"
    logger = RunLogger(tmp_path, api_key=secret)
    logger.emit("run.started", user_input=f"query {secret}")
    logger.emit(
        "model.response",
        status_code=200,
        raw={
            "choices": [{"message": {"content": f"response {secret}"}}],
            "headers": {"Authorization": f"Bearer {secret}", "x-other": "ok"},
            "api_key": secret,
        },
    )
    logger.emit("run.completed", answer=f"response {secret}", duration_ms=1, status="completed")

    events = read_events(logger)
    assert events[0]["user_input"] == "query [REDACTED]"
    assert events[1]["raw"]["choices"][0]["message"]["content"] == "response [REDACTED]"
    assert events[1]["raw"]["headers"] == {"x-other": "ok"}
    assert "api_key" not in events[1]["raw"]
    for path in (logger.events_path, logger.log_path):
        text = path.read_text(encoding="utf-8")
        assert secret not in text
        assert "Bearer" not in text


# T03 / AC04: a blocked run directory fails explicitly.
def test_creation_failure(tmp_path):
    root = tmp_path / "runs"
    root.write_text("blocked", encoding="utf-8")

    with pytest.raises(LogWriteError):
        RunLogger(root)


# T03 / AC04: failure writing either file propagates and preserves previous events.
@pytest.mark.parametrize("filename", ["events.jsonl", "run.log"])
def test_append_failure(tmp_path, monkeypatch, filename):
    logger = RunLogger(tmp_path)
    logger.emit("run.started", user_input="你好")
    original_open = Path.open

    def failing_open(path, mode="r", *args, **kwargs):
        if path.name == filename and mode == "a":
            raise OSError("disk full")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", failing_open)

    with pytest.raises(LogWriteError, match=filename):
        logger.emit("model.request", body={"model": "test"}, base_url="https://example.test/v1")

    types = [event["type"] for event in read_events(logger)]
    assert types == (
        ["run.started"] if filename == "events.jsonl" else ["run.started", "model.request"]
    )


# T03 / AC04: invalid event data raises a logging error without writing a partial event.
def test_serialization_failure(tmp_path):
    logger = RunLogger(tmp_path)

    with pytest.raises(LogWriteError, match="events.jsonl"):
        logger.emit("model.response", raw=object())

    assert logger.events_path.read_text(encoding="utf-8") == ""
    assert logger.log_path.read_text(encoding="utf-8") == ""
