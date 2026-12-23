import json

import httpx
import pytest

from bokai_agent.config import ConfigError, Settings
from bokai_agent.model_client import ModelError, OpenAICompatibleClient


MESSAGES = [{"role": "user", "content": "你好，你是谁？"}]


def completion(content="你好！", **message_fields):
    return {
        "choices": [{
            "message": {"content": content, **message_fields},
            "finish_reason": "stop",
        }]
    }


def make_client(handler):
    return OpenAICompatibleClient(
        model="test-model",
        base_url="https://example.test/v1",
        api_key="test-key",
        transport=httpx.MockTransport(handler),
    )


# T02 / AC02, AC03: different providers preserve the URL prefix, model, key, and exact input.
@pytest.mark.parametrize("base_url, model, key", [
    ("https://example.test/v1", "model-a", "test-key-a"),
    ("https://another.test/compatible-mode/v1/", "model-b", "test-key-b"),
])
def test_request(base_url, model, key):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json=completion())

    client = OpenAICompatibleClient(
        model=model,
        base_url=base_url,
        api_key=key,
        transport=httpx.MockTransport(handler),
    )

    assert client.generate(MESSAGES) == "你好！"
    assert len(requests) == 1
    request = requests[0]
    assert str(request.url) == base_url.rstrip("/") + "/chat/completions"
    assert request.method == "POST"
    assert request.headers["Authorization"] == f"Bearer {key}"
    assert json.loads(request.content) == {
        "model": model,
        "messages": MESSAGES,
        "stream": False,
    }


# T02 / AC02: .env provides defaults; process environment takes priority.
def test_settings(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text(
        "AGENT_MODEL=file-model\n"
        "AGENT_MODEL_BASE_URL=https://example.test/v1\n"
        "AGENT_API_KEY=file-key\n",
        encoding="utf-8",
    )
    for name in ("AGENT_MODEL", "AGENT_MODEL_BASE_URL", "AGENT_API_KEY"):
        monkeypatch.setenv(name, "temporary")
        monkeypatch.delenv(name)
    monkeypatch.setenv("AGENT_MODEL", "environment-model")

    settings = Settings.from_env(path)

    assert settings.model == "environment-model"
    assert settings.base_url == "https://example.test/v1"
    assert settings.api_key == "file-key"


# T03 / AC04: usable final text is preserved with optional or vendor-specific fields.
@pytest.mark.parametrize("raw", [
    completion("第一行\n第二行"),
    completion("第一行\n第二行", reasoning_content="内部推理"),
    {"choices": [{"message": {"content": "第一行\n第二行"}}]},
    {**completion("第一行\n第二行"), "usage": {"total_tokens": 8}},
])
def test_final_text(raw):
    client = make_client(lambda request: httpx.Response(200, json=raw))

    assert client.generate(MESSAGES) == "第一行\n第二行"


# T03 / AC04: empty, malformed, unexpected tool calls, truncation and filtering cannot complete a run.
@pytest.mark.parametrize("raw", [
    {},
    [],
    {"choices": []},
    {"choices": "invalid"},
    {"choices": [None]},
    {"choices": [{"message": None}]},
    completion(None),
    completion("   "),
    completion(42),
    completion("有正文", tool_calls=[{"id": "call-1"}]),
    completion("有正文", function_call={"name": "unexpected"}),
    {"choices": [{"message": {"content": "残缺"}, "finish_reason": "length"}]},
    {"choices": [{"message": {"content": "内容"}, "finish_reason": "content_filter"}]},
    {"choices": [{"message": {"content": "内容"}, "finish_reason": "tool_calls"}]},
    {"error": {"message": "upstream error"}, **completion()},
])
def test_invalid_response(raw):
    client = make_client(lambda request: httpx.Response(200, json=raw))

    with pytest.raises(ModelError):
        client.generate(MESSAGES)


# T03 / AC04: invalid JSON is a model response failure.
def test_non_json_response():
    client = make_client(lambda request: httpx.Response(200, text="not JSON"))

    with pytest.raises(ModelError, match="JSON"):
        client.generate(MESSAGES)


# T04 / AC05: each missing configuration item is reported before a request.
@pytest.mark.parametrize("missing", ["AGENT_MODEL", "AGENT_MODEL_BASE_URL", "AGENT_API_KEY"])
def test_missing_configuration(tmp_path, monkeypatch, missing):
    monkeypatch.setenv("AGENT_MODEL", "test-model")
    monkeypatch.setenv("AGENT_MODEL_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("AGENT_API_KEY", "test-key")
    monkeypatch.delenv(missing)

    with pytest.raises(ConfigError, match=missing):
        Settings.from_env(tmp_path / ".env")


# T04 / AC05: invalid base URLs are rejected without disclosing their contents.
@pytest.mark.parametrize("base_url", [
    "example.test",
    "ftp://example.test",
    "https://user:test-key@example.test/v1",
    "https://example.test/v1?key=test-key",
])
def test_invalid_base_url(tmp_path, monkeypatch, base_url):
    monkeypatch.setenv("AGENT_MODEL", "test-model")
    monkeypatch.setenv("AGENT_MODEL_BASE_URL", base_url)
    monkeypatch.setenv("AGENT_API_KEY", "test-key")

    with pytest.raises(ConfigError, match="AGENT_MODEL_BASE_URL") as error:
        Settings.from_env(tmp_path / ".env")

    assert "test-key" not in str(error.value)


# T04 / AC05: HTTP error status is reported, with raw response content kept private.
@pytest.mark.parametrize("status", [401, 429, 500])
def test_http_error(status):
    client = make_client(lambda request: httpx.Response(status, text="secret: test-key"))

    with pytest.raises(ModelError, match=str(status)) as error:
        client.generate(MESSAGES)

    assert "test-key" not in str(error.value)


# T04 / AC05: timeout and network errors are safely categorized.
@pytest.mark.parametrize("exception, message", [
    (httpx.ReadTimeout, "超时"),
    (httpx.ConnectError, "请求失败"),
])
def test_network_error(exception, message):
    def handler(request):
        raise exception("secret: test-key", request=request)

    client = make_client(handler)

    with pytest.raises(ModelError, match=message) as error:
        client.generate(MESSAGES)

    assert "test-key" not in str(error.value)
