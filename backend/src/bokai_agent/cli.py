import argparse
import sys

from .agent_loop import AgentLoop
from .config import ConfigError, Settings
from .model_client import ModelError, OpenAICompatibleClient


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="agent-loop",
        description="博凯工厂管理系统 CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    chat = subparsers.add_parser("chat", help="与小凯对话")
    chat.add_argument("text", help="输入消息")
    args = parser.parse_args()

    if not args.text.strip():
        parser.error("输入消息不能为空")

    try:
        settings = Settings.from_env()
        model = OpenAICompatibleClient(
            model=settings.model,
            base_url=settings.base_url,
            api_key=settings.api_key,
        )
        answer = AgentLoop(model).run(args.text)
    except (ConfigError, ModelError) as error:
        print(error, file=sys.stderr)
        return 1

    print(answer)
    return 0
