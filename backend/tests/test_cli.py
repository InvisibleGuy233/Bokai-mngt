import os
import subprocess


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["agent-loop", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        check=False,
    )


# T01 / AC01: the installed CLI displays usage and the chat subcommand.
def test_help():
    result = run_cli("--help")

    assert result.returncode == 0, result.stderr
    assert "usage: agent-loop" in result.stdout
    assert "chat" in result.stdout


# T02 / AC02: the chat command returns the exact agreed greeting.
def test_chat():
    result = run_cli("chat", "你好，你是谁？")

    assert result.returncode == 0, result.stderr
    assert result.stdout == "您好，供应商A，我是您的管理系统小凯。\n"
