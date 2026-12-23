from typing import Protocol

import httpx


class ModelError(Exception):
    """A model request or response failed."""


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
    ) -> None:
        self.model = model
        self.base_url = base_url
        self._api_key = api_key
        self._transport = transport

    def generate(self, messages: list[dict[str, str]]) -> str:
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        try:
            with httpx.Client(
                base_url=self.base_url,
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=120.0,
                transport=self._transport,
            ) as client:
                response = client.post("chat/completions", json=body)
        except httpx.TimeoutException:
            raise ModelError("模型请求超时（120 秒）") from None
        except httpx.InvalidURL:
            raise ModelError("模型请求失败，请检查接口地址") from None
        except httpx.HTTPError:
            raise ModelError("模型请求失败，请检凭据及网络连接") from None
        except UnicodeError:
            raise ModelError("发送的内容无法编码，请检查输入的内容") from None

        if not response.is_success:
            raise ModelError(f"模型接口返回 HTTP {response.status_code}")

        try:
            raw = response.json()
        except ValueError:
            raise ModelError("模型接口返回的内容无法解析为 JSON") from None
        return parse_chat_completion(raw)
