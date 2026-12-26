import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4


class LogWriteError(Exception):
    """A required run log could not be created or written."""


class EventSink(Protocol):
    def emit(self, event_type: str, **data: object) -> None:
        """Record an execution event."""
        ...


class NullSink:
    def emit(self, event_type: str, **data: object) -> None:
        pass


def _preview(value: object, limit: int = 100) -> str:
    """Keep human-readable log entries short and on one line."""
    text = str(value).replace("\r", " ").replace("\n", " ").replace("\t", " ")
    if len(text) > limit:
        text = text[:limit - 1] + "…"
    return json.dumps(text, ensure_ascii=False)


def _usage_summary(raw: object) -> str:
    usage = raw.get("usage") if isinstance(raw, dict) else None
    if not isinstance(usage, dict):
        return "用量=未知"

    fields = []
    for name, label in (
        ("prompt_tokens", "输入"),
        ("completion_tokens", "输出"),
        ("total_tokens", "合计"),
    ):
        value = usage.get(name)
        fields.append(f"{label}={value if type(value) is int and value >= 0 else '未知'}")
    for container, name, label in (
        ("prompt_tokens_details", "cached_tokens", "缓存Token"),
        ("completion_tokens_details", "reasoning_tokens", "推理Token"),
    ):
        details = usage.get(container)
        if isinstance(details, dict):
            value = details.get(name)
            if type(value) is int and value >= 0:
                fields.append(f"{label}={value}")
    return "用量 " + " ".join(fields)


def _response_summary(event: dict) -> str:
    fields = [
        f"HTTP={event.get('status_code')}",
        f"请求耗时={event.get('duration_ms', '未知')}ms",
    ]
    raw = event.get("raw")
    if isinstance(raw, dict):
        for name, label in (("id", "响应ID"), ("model", "返回模型")):
            if raw.get(name) is not None:
                fields.append(f"{label}={_preview(raw[name])}")

        choices = raw.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            choice = choices[0]
            fields.append(f"结束原因={_preview(choice.get('finish_reason') or '未知')}")
            message = choice.get("message")
            if isinstance(message, dict):
                reasoning = message.get("reasoning_content")
                if isinstance(reasoning, str):
                    fields.append(f"推理字符数={len(reasoning)}")

        error = raw.get("error")
        if isinstance(error, dict):
            for name, label in (("code", "供应商错误码"), ("message", "供应商错误")):
                if name in error:
                    fields.append(f"{label}={_preview(error[name])}")
        elif isinstance(error, str):
            fields.append(f"供应商错误={_preview(error)}")
    elif "raw_text" in event:
        fields.append(f"响应摘要={_preview(event['raw_text'])}")

    fields.append(_usage_summary(raw))
    return " ".join(fields)


def _summary(event: dict) -> str:
    kind = event["type"]
    level = "ERROR" if kind in ("model.error", "run.failed") else "INFO"
    prefix = f"{event['ts']} {level} run_id={event['run_id']} seq={event['seq']} {kind}"
    if kind == "run.started":
        query = event.get("user_input", "")
        detail = f"输入字符数={len(query)} 请求={_preview(query)}"
    elif kind == "model.request":
        body = event.get("body")
        if not isinstance(body, dict):
            body = {}
        messages = body.get("messages")
        count = len(messages) if isinstance(messages, list) else "未知"
        detail = (
            f"模型={_preview(body.get('model', ''))} "
            f"{event.get('method', '未知')} 地址={_preview(event.get('url', event.get('base_url', '')), 200)} "
            f"消息数={count} 流式={body.get('stream', '未知')} 超时={event.get('timeout_s', '未知')}s"
        )
    elif kind == "model.response":
        detail = _response_summary(event)
    elif kind == "model.error":
        detail = (
            f"类别={event.get('category')} HTTP={event.get('status_code')} "
            f"耗时={event.get('duration_ms', '未知')}ms 错误={_preview(event.get('message', ''))}"
        )
    elif kind in ("tool.requested", "tool.executed"):
        field, label = ("arguments", "参数") if kind == "tool.requested" else ("result", "结果")
        detail = (
            f"工具={_preview(event['name'])} call_id={_preview(event['call_id'])} "
            f"{label}={_preview(event[field])}"
        )
    elif kind == "run.completed":
        answer = event.get("answer", "")
        detail = (
            f"答复字符数={len(answer)} 答复={_preview(answer, 300)} "
            f"总耗时={event.get('duration_ms')}ms 状态=completed"
        )
    elif kind == "run.failed":
        detail = f"原因={_preview(event.get('reason', ''))} 耗时={event.get('duration_ms')}ms"
    else:
        detail = ""
    return f"{prefix} {detail}".rstrip()


class RunLogger:
    """Append each event to the detailed JSONL and its readable run log."""

    def __init__(self, root: Path = Path("runs"), *, api_key: str = "") -> None:
        self.run_id = uuid4().hex
        self.run_dir = Path(root) / self.run_id
        self.events_path = self.run_dir / "events.jsonl"
        self.log_path = self.run_dir / "run.log"
        self._seq = 0
        self._api_key = api_key

        try:
            self.run_dir.mkdir(parents=True, exist_ok=False)
            self.events_path.touch(exist_ok=False)
            self.log_path.touch(exist_ok=False)
        except OSError as error:
            raise LogWriteError(
                f"日志目录或文件创建失败 {self.run_dir} ({type(error).__name__})"
            ) from None

    def _redact(self, value: Any) -> Any:
        if isinstance(value, str):
            return value.replace(self._api_key, "[REDACTED]") if self._api_key else value
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                if isinstance(key, str):
                    normalized = key.lower().replace("-", "_")
                    if normalized in ("authorization", "proxy_authorization", "api_key", "x_api_key"):
                        continue
                result[self._redact(key)] = self._redact(item)
            return result
        if isinstance(value, (list, tuple)):
            return [self._redact(item) for item in value]
        return value

    def emit(self, event_type: str, **data: object) -> None:
        path = self.events_path
        try:
            event = {
                **self._redact(data),
                "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "run_id": self.run_id,
                "seq": self._seq + 1,
                "type": event_type,
            }
            line = json.dumps(event, ensure_ascii=False, allow_nan=False)
            with path.open("a", encoding="utf-8", newline="\n") as file:
                file.write(line + "\n")
            self._seq += 1

            path = self.log_path
            with path.open("a", encoding="utf-8", newline="\n") as file:
                file.write(_summary(event) + "\n")
        except (OSError, TypeError, ValueError, RecursionError) as error:
            raise LogWriteError(
                f"日志写入失败 {event_type} {path.name} ({type(error).__name__})"
            ) from None
