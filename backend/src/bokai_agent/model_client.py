from collections.abc import Sequence
from dataclasses import dataclass
from time import monotonic
from typing import Protocol

import httpx

from .run_log import EventSink, NullSink
from .tools import ToolSpec


CHAT_COMPLETIONS_PATH = "chat/completions"
MODEL_TIMEOUT_S = 120.0


class ModelError(Exception):
    """A model request or response failed."""

    def __init__(
        self,
        message: str,
        *,
        category: str = "protocol_error",
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.status_code = status_code


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    name: str
    arguments: str
    content: str | None = None
    reasoning_content: str | None = None

    def to_assistant_message(self) -> dict[str, object]:
        message: dict[str, object] = {
            "role": "assistant",
            "content": self.content,
            "tool_calls": [{
                "id": self.call_id,
                "type": "function",
                "function": {"name": self.name, "arguments": self.arguments},
            }],
        }
        # Some reasoning models require this field on the continuation request.
        if self.reasoning_content is not None:
            message["reasoning_content"] = self.reasoning_content
        return message


class ModelClient(Protocol):
    def generate(self, messages: list[dict[str, object]]) -> str | ToolCall:
        """Return final text or a tool request, or raise ModelError."""
        ...


def _parse_tool_call(message: dict, calls: object) -> ToolCall:
    if not isinstance(calls, list) or not calls:
        raise ModelError("模型响应缺少有效的工具调用")
    if len(calls) != 1:
        raise ModelError("每次响应仅支持一个工具调用")

    call = calls[0]
    if not isinstance(call, dict) or call.get("type") != "function":
        raise ModelError("模型响应中的工具调用格式无效")
    call_id = call.get("id")
    if not isinstance(call_id, str) or not call_id.strip():
        raise ModelError("工具调用缺少有效的调用 ID")

    function = call.get("function")
    if not isinstance(function, dict):
        raise ModelError("模型响应中的工具调用缺少函数信息")
    name = function.get("name")
    arguments = function.get("arguments")
    if not isinstance(name, str) or not name.strip() or not isinstance(arguments, str):
        raise ModelError("工具调用的名称或参数格式无效")

    content = message.get("content")
    reasoning = message.get("reasoning_content")
    return ToolCall(
        call_id,
        name,
        arguments,
        content=content if isinstance(content, str) else None,
        reasoning_content=reasoning if isinstance(reasoning, str) else None,
    )


def parse_chat_completion(raw: object, *, allow_tools: bool = False) -> str | ToolCall:
    """Normalize an OpenAI-compatible response into text or one tool call."""
    if not isinstance(raw, dict) or raw.get("error") is not None:
        raise ModelError("模型接口返回异常响应")

    choices = raw.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ModelError("模型响应缺少有效的 choices")

    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ModelError("模型响应缺少有效的 message")

    finish_reason = choice.get("finish_reason")
    if finish_reason == "length":
        raise ModelError("模型答复被截断")
    if finish_reason == "content_filter":
        raise ModelError("模型答复受到内容过滤")
    if message.get("function_call") or finish_reason == "function_call":
        raise ModelError("模型返回了当前不支持的工具调用格式")

    calls = message.get("tool_calls")
    if calls not in (None, []) or finish_reason == "tool_calls":
        if not allow_tools:
            raise ModelError("模型返回了当前不支持的工具调用")
        return _parse_tool_call(message, calls)

    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ModelError("模型响应缺少有效的最终文本")

    return content


class OpenAICompatibleClient:
    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        tools: Sequence[ToolSpec] = (),
        transport: httpx.BaseTransport | None = None,
        sink: EventSink | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self._api_key = api_key
        self._tools = tuple(tools)
        self._transport = transport
        self.sink = sink if sink is not None else NullSink()

    def generate(self, messages: list[dict[str, object]]) -> str | ToolCall:
        body: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        if self._tools:
            body["tools"] = [tool.to_openai() for tool in self._tools]
            body["tool_choice"] = "auto"

        self.sink.emit(
            "model.request",
            body=body,
            base_url=self.base_url,
            method="POST",
            url=f"{self.base_url.rstrip('/')}/{CHAT_COMPLETIONS_PATH}",
            timeout_s=MODEL_TIMEOUT_S,
        )
        started = monotonic()
        try:
            response = self._request(body)
            duration_ms = round((monotonic() - started) * 1000)
            return self._handle_response(response, duration_ms)
        except ModelError as error:
            self.sink.emit(
                "model.error",
                category=error.category,
                message=str(error),
                status_code=error.status_code,
                duration_ms=round((monotonic() - started) * 1000),
            )
            raise

    def _request(self, body: dict) -> httpx.Response:
        try:
            with httpx.Client(
                base_url=self.base_url,
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=MODEL_TIMEOUT_S,
                transport=self._transport,
            ) as client:
                return client.post(CHAT_COMPLETIONS_PATH, json=body)
        except httpx.TimeoutException:
            raise ModelError("模型请求超时（120 秒）", category="timeout") from None
        except httpx.InvalidURL:
            raise ModelError("模型请求失败，请检查接口地址", category="invalid_url") from None
        except httpx.HTTPError:
            raise ModelError("模型请求失败，请检凭据及网络连接", category="network") from None
        except UnicodeError:
            raise ModelError("发送的内容无法编码，请检查输入的内容", category="encoding") from None

    def _handle_response(self, response: httpx.Response, duration_ms: int) -> str | ToolCall:
        try:
            detail = {"raw": response.json()}
        except ValueError:
            detail = {"raw_text": response.text}
        self.sink.emit(
            "model.response",
            status_code=response.status_code,
            duration_ms=duration_ms,
            **detail,
        )

        if not response.is_success:
            raise ModelError(
                f"模型接口返回 HTTP {response.status_code}",
                category="http",
                status_code=response.status_code,
            )
        if "raw" not in detail:
            raise ModelError(
                "模型接口返回的内容无法解析为 JSON",
                status_code=response.status_code,
            )

        try:
            return parse_chat_completion(detail["raw"], allow_tools=bool(self._tools))
        except ModelError as error:
            error.status_code = response.status_code
            raise
