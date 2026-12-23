import json
import os
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest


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


@pytest.fixture(params=[200, 401])
def mock_model_server(request, tmp_path):
    status = request.param
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body, self.headers["Authorization"]))
            data = {
                "choices": [{"message": {"content": "这是真实接口返回的测试答复。"}}]
            } if status == 200 else {"error": "secret: local-test-key"}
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

    assert requests == [
        ("/v1/chat/completions", {
            "model": "mock-model",
            "messages": [{"role": "user", "content": "你好，你是谁？"}],
            "stream": False,
        }, "Bearer local-test-key"),
    ]
    if status == 200:
        assert result.returncode == 0, result.stderr
        assert result.stdout == "这是真实接口返回的测试答复。\n"
    else:
        assert result.returncode != 0
        assert result.stdout == ""
        assert "401" in result.stderr
        assert "local-test-key" not in result.stderr


# T04 / AC05: missing settings produce a clear error through the real CLI entrypoint.
def test_chat_without_configuration(tmp_path):
    result = run_cli("chat", "你好", cwd=tmp_path)

    assert result.returncode != 0
    assert result.stdout == ""
    assert "AGENT_MODEL" in result.stderr
