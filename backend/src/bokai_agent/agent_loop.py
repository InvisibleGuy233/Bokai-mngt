from time import monotonic

from .model_client import ModelClient, ModelError
from .run_log import EventSink, NullSink


class AgentLoop:
    def __init__(self, model: ModelClient, *, sink: EventSink | None = None) -> None:
        self.model = model
        self.sink = sink if sink is not None else NullSink()

    def run(self, user_input: str) -> str:
        """Execute one run and return the model's final reply."""
        started = monotonic()
        self.sink.emit("run.started", user_input=user_input)
        messages = [{"role": "user", "content": user_input}]
        try:
            answer = self.model.generate(messages)
        except ModelError as error:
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
