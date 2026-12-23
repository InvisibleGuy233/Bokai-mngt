import argparse


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="agent-loop",
        description="博凯工厂管理系统 CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    chat = subparsers.add_parser("chat", help="与小凯对话")
    chat.add_argument("text", help="输入消息")
    parser.parse_args()

    print("您好，供应商A，我是您的管理系统小凯。")
    return 0
