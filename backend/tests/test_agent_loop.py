import json

import pytest

from bokai_agent.agent_loop import AgentLoop
from bokai_agent.model_client import ModelError
from bokai_agent.run_log import LogWriteError, RunLogger


class ScriptedModel:
    def __init__(self, answer="模型的真实答复", error=None):
        self.answer = answer
        self.error = error
        self.requests = []

    def generate(self, messages):
        self.requests.append(messages)
        if self.error:
            raise self.error
        return self.answer


# T01 / AC01, AC03: each run sends only its own user message and calls the model once.
def test_single_turn():
    model = ScriptedModel()
    loop = AgentLoop(model)

    assert loop.run("你好，你是谁？") == model.answer
    assert model.requests == [[{"role": "user", "content": "你好，你是谁？"}]]

    assert loop.run("另一个问题") == model.answer
    assert model.requests[1:] == [[{"role": "user", "content": "另一个问题"}]]


# T01 / AC05: a failed model call ends the run without retrying.
def test_model_failure():
    model = ScriptedModel(error=ModelError("模型请求失败"))

    with pytest.raises(ModelError, match="模型请求失败"):
        AgentLoop(model).run("你好")

    assert len(model.requests) == 1


# T02 / AC03: the run records its failure and preserves the original error.
def test_run_failure_log(tmp_path):
    logger = RunLogger(tmp_path)
    model = ScriptedModel(error=ModelError("模型请求失败"))

    with pytest.raises(ModelError, match="模型请求失败"):
        AgentLoop(model, sink=logger).run("你好")

    events = [
        json.loads(line)
        for line in logger.events_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [event["type"] for event in events] == ["run.started", "run.failed"]
    assert events[-1]["status"] == "failed"
    assert "模型请求失败" in events[-1]["reason"]
    assert len(model.requests) == 1


# T03 / AC04: failing to record run.started prevents model execution.
def test_log_failure_prevents_run(tmp_path):
    logger = RunLogger(tmp_path)
    logger.events_path.unlink()
    logger.events_path.mkdir()
    model = ScriptedModel()

    with pytest.raises(LogWriteError):
        AgentLoop(model, sink=logger).run("你好")

    assert model.requests == []
