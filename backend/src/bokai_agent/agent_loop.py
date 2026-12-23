from .model_client import ModelClient


class AgentLoop:
    def __init__(self, model: ModelClient) -> None:
        self.model = model

    def run(self, user_input: str) -> str:
        """Execute one run and return the model's final reply."""
        messages = [{"role": "user", "content": user_input}]
        return self.model.generate(messages)
