import json
from collections.abc import Sequence
from time import monotonic

from .model_client import ModelClient, ModelError, ToolCall
from .run_log import EventSink, NullSink
from .tools import Tool, ToolError


class AgentLoop:
    def __init__(
        self,
        model: ModelClient,
        *,
        tools: Sequence[Tool] = (),
        sink: EventSink | None = None,
    ) -> None:
        self.model = model
        self.tools = {tool.spec.name: tool for tool in tools}
        self.sink = sink if sink is not None else NullSink()

    def run(self, user_input: str) -> str:
        """Execute one run and return the model's final reply."""
        started = monotonic()
        self.sink.emit("run.started", user_input=user_input)
        messages: list[dict[str, object]] = [{"role": "user", "content": user_input}]
        try:
            answer = self.model.generate(messages)
            if isinstance(answer, ToolCall):
                result = self._execute_tool(answer)
                answer = self.model.generate([
                    *messages,
                    answer.to_assistant_message(),
                    {"role": "tool", "tool_call_id": answer.call_id, "content": result},
                ])
                if isinstance(answer, ToolCall):
                    raise ToolError("模型尝试再次调用工具，每次运行只允许执行一次")
        except (ModelError, ToolError) as error:
            self.sink.emit(
                "run.failed",
                reason=str(error),
                duration_ms=round((monotonic() - started) * 1000),
                status="failed",
            )
            raise

        self.sink.emit(
            "run.completed",
            answer=answer,
            duration_ms=round((monotonic() - started) * 1000),
            status="completed",
        )
        return answer

    def _execute_tool(self, call: ToolCall) -> str:
        self.sink.emit(
            "tool.requested", name=call.name, call_id=call.call_id, arguments=call.arguments
        )
        tool = self.tools.get(call.name)
        if tool is None:
            raise ToolError("模型请求了未注册的工具")

        try:
            args = json.loads(call.arguments)
        except (ValueError, RecursionError):
            raise ToolError("工具参数必须是有效的 JSON 对象") from None
        if not isinstance(args, dict):
            raise ToolError("工具参数必须是有效的 JSON 对象")

        result = tool.run(args)
        self.sink.emit("tool.executed", name=call.name, call_id=call.call_id, result=result)
        return result
