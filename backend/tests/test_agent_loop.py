import pytest

from bokai_agent.agent_loop import AgentLoop
from bokai_agent.model_client import ModelError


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
