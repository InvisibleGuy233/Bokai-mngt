import json
import os
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest


WEATHER_CALL = {
    "id": "call-weather-1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"location":"温州"}'},
}


def run_cli(*args: str, cwd) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    for name in ("AGENT_MODEL", "AGENT_MODEL_BASE_URL", "AGENT_API_KEY"):
        env.pop(name, None)
    env["PYTHONIOENCODING"] = "utf-8"
    env["NO_PROXY"] = "127.0.0.1"
    return subprocess.run(
        ["agent-loop", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=cwd,
        timeout=10,
        check=False,
    )


# T05 / AC06: help works without model configuration.
def test_help(tmp_path):
    result = run_cli("--help", cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    assert "usage: agent-loop" in result.stdout
    assert "chat" in result.stdout
    assert not (tmp_path / "runs").exists()


@pytest.fixture(params=[200, 401])
def mock_model_server(request, tmp_path):
    scenario = request.param
    status = 200 if scenario == "weather" else scenario
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body, self.headers["Authorization"]))
            data = {
                "id": "response-test-id",
                "model": "mock-model-returned",
                "choices": [{
                    "message": {
                        "content": "这是真实接口返回的测试答复。",
                        "reasoning_content": "测试推理内容",
                    },
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 6,
                    "total_tokens": 11,
                    "completion_tokens_details": {"reasoning_tokens": 2},
                    "prompt_tokens_details": {"cached_tokens": 3},
                },
                "provider_detail": "完整响应额外字段",
            } if status == 200 else {"error": "secret: local-test-key"}
            if scenario == "weather":
                if len(requests) == 1:
                    data["choices"] = [{
                        "message": {
                            "content": None,
                            "reasoning_content": "mock provider metadata",
                            "tool_calls": [WEATHER_CALL],
                        },
                        "finish_reason": "tool_calls",
                    }]
                else:
                    data["choices"][0]["message"]["content"] = "温州今天天气真不错！"
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        port = server.server_port
        (tmp_path / ".env").write_text(
            f"AGENT_MODEL=mock-model\n"
            f"AGENT_MODEL_BASE_URL=http://127.0.0.1:{port}/v1\n"
            f"AGENT_API_KEY=local-test-key\n",
            encoding="utf-8",
        )
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield status, requests
        finally:
            server.shutdown()
            thread.join()


# T05 / AC01, AC05, AC06: the installed chat command uses the HTTP service and reports its result.
def test_chat(tmp_path, mock_model_server):
    status, requests = mock_model_server

    result = run_cli("chat", "你好，你是谁？", cwd=tmp_path)

    assert len(requests) == 1
    path, body, authorization = requests[0]
    assert path == "/v1/chat/completions"
    assert authorization == "Bearer local-test-key"
    assert body["model"] == "mock-model"
    assert body["messages"] == [{"role": "user", "content": "你好，你是谁？"}]
    assert body["stream"] is False
    assert body["tool_choice"] == "auto"
    assert [tool["function"]["name"] for tool in body["tools"]] == ["get_weather"]
    # Log T01 / AC01, AC02 and T02 / AC03: the two files record the real execution.
    run_dir, = (tmp_path / "runs").iterdir()
    events_path = run_dir / "events.jsonl"
    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    summary = (run_dir / "run.log").read_text(encoding="utf-8")
    assert events[0]["user_input"] == "你好，你是谁？"
    assert events[1]["body"] == requests[0][1]
    assert events[2]["status_code"] == status
    assert events[1]["method"] == "POST"
    assert events[1]["url"].endswith("/v1/chat/completions")
    assert events[1]["timeout_s"] == 120
    assert events[2]["duration_ms"] >= 0
    assert "mock-model" in summary
    assert "POST" in summary
    assert "/v1/chat/completions" in summary
    assert "消息数=1" in summary
    assert "超时=120" in summary
    assert "请求耗时=" in summary
    assert "你好，你是谁？" in summary
    assert "local-test-key" not in events_path.read_text(encoding="utf-8")
    assert "local-test-key" not in summary
    if status == 200:
        assert result.returncode == 0, result.stderr
        assert result.stdout == "这是真实接口返回的测试答复。\n"
        assert result.stderr == ""
        assert [e["type"] for e in events] == [
            "run.started", "model.request", "model.response", "run.completed"
        ]
        assert events[2]["raw"]["provider_detail"] == "完整响应额外字段"
        assert events[2]["raw"]["usage"]["total_tokens"] == 11
        assert events[-1]["answer"] == "这是真实接口返回的测试答复。"
        assert "完整响应额外字段" not in summary
        assert "响应ID=" in summary and "response-test-id" in summary
        assert "mock-model-returned" in summary
        assert '结束原因="stop"' in summary
        assert "推理Token=2" in summary
        assert "缓存Token=3" in summary
        assert "测试推理内容" not in summary
        assert "合计=11" in summary
    else:
        assert result.returncode != 0
        assert result.stdout == ""
        assert "401" in result.stderr
        assert run_dir.name in result.stderr
        assert "local-test-key" not in result.stderr
        assert [e["type"] for e in events] == [
            "run.started", "model.request", "model.response", "model.error", "run.failed"
        ]
        assert "ERROR" in summary


# Tool T01, T03 / AC01, AC02, AC04, AC05: real CLI round-trips the matched tool result.
@pytest.mark.parametrize("mock_model_server", ["weather"], indirect=True)
def test_chat_with_weather_tool(tmp_path, mock_model_server):
    _, requests = mock_model_server

    result = run_cli("chat", "温州天气如何", cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    assert result.stdout == "温州今天天气真不错！\n"
    assert result.stderr == ""
    first, second = (request[1] for request in requests)
    assert first["messages"] == [{"role": "user", "content": "温州天气如何"}]
    tool, = first["tools"]
    assert tool["type"] == "function"
    assert tool["function"]["name"] == "get_weather"
    schema = tool["function"]["parameters"]
    assert schema["required"] == ["location"]
    assert schema["properties"]["location"]["type"] == "string"
    assert schema["additionalProperties"] is False
    assert second["tools"] == first["tools"]
    assert second["messages"] == [
        *first["messages"],
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "mock provider metadata",
            "tool_calls": [WEATHER_CALL],
        },
        {"role": "tool", "tool_call_id": "call-weather-1", "content": "温州今天天气真不错"},
    ]

    run_dir, = (tmp_path / "runs").iterdir()
    events = [
        json.loads(line)
        for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [event["type"] for event in events] == [
        "run.started", "model.request", "model.response", "tool.requested",
        "tool.executed", "model.request", "model.response", "run.completed",
    ]
    assert events[3]["call_id"] == events[4]["call_id"] == "call-weather-1"
    assert json.loads(events[3]["arguments"]) == {"location": "温州"}
    assert events[4]["result"] == "温州今天天气真不错"
    assert events[5]["body"] == second
    summary = (run_dir / "run.log").read_text(encoding="utf-8")
    assert 'tool.requested 工具="get_weather" call_id="call-weather-1"' in summary
    assert 'tool.executed 工具="get_weather" call_id="call-weather-1"' in summary
    assert "mock provider metadata" not in summary


# Log T03 / AC04: an invalid log root fails without sending a model request.
def test_chat_with_blocked_log_directory(tmp_path, mock_model_server):
    _, requests = mock_model_server
    (tmp_path / "runs").write_text("blocked", encoding="utf-8")

    result = run_cli("chat", "你好", cwd=tmp_path)

    assert result.returncode != 0
    assert result.stdout == ""
    assert "日志" in result.stderr
    assert requests == []


# T04 / AC05: missing settings produce a clear error through the real CLI entrypoint.
def test_chat_without_configuration(tmp_path):
    result = run_cli("chat", "你好", cwd=tmp_path)

    assert result.returncode != 0
    assert result.stdout == ""
    assert "AGENT_MODEL" in result.stderr
