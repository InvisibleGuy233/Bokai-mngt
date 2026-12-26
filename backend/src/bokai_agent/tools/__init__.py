from dataclasses import dataclass
from typing import Protocol


class ToolError(Exception):
    """A tool call could not be executed."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, object]

    def to_openai(self) -> dict[str, object]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class Tool(Protocol):
    @property
    def spec(self) -> ToolSpec: ...

    def run(self, args: dict[str, object]) -> str: ...
