from time import monotonic
from typing import Protocol

import httpx

from .run_log import EventSink, NullSink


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


class ModelClient(Protocol):
    def generate(self, messages: list[dict[str, str]]) -> str:
        """Return the final model text or raise ModelError."""
        ...


def parse_chat_completion(raw: object) -> str:
    """Normalize an OpenAI-compatible response into its final text."""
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
    if (message.get("tool_calls") or message.get("function_call")
            or finish_reason in ("tool_calls", "function_call")):
        raise ModelError("模型返回了当前不支持的工具调用")
    if finish_reason == "length":
        raise ModelError("模型答复被截断")
    if finish_reason == "content_filter":
        raise ModelError("模型答复受到内容过滤")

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
        transport: httpx.BaseTransport | None = None,
        sink: EventSink | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self._api_key = api_key
        self._transport = transport
        self.sink = sink if sink is not None else NullSink()

    def generate(self, messages: list[dict[str, str]]) -> str:
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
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

    def _handle_response(self, response: httpx.Response, duration_ms: int) -> str:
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
            return parse_chat_completion(detail["raw"])
        except ModelError as error:
            error.status_code = response.status_code
            raise
