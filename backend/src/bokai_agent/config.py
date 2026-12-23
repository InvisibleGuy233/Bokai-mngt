import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv


class ConfigError(Exception):
    """Invalid or missing model configuration."""


@dataclass(frozen=True)
class Settings:
    model: str
    base_url: str
    api_key: str = field(repr=False)

    @classmethod
    def from_env(cls, env_file: Path = Path(".env")) -> "Settings":
        load_dotenv(env_file, override=False)

        model = os.getenv("AGENT_MODEL", "").strip()
        base_url = os.getenv("AGENT_MODEL_BASE_URL", "").strip()
        api_key = os.getenv("AGENT_API_KEY", "").strip()
        missing = [
            name for name, value in (
                ("AGENT_MODEL", model),
                ("AGENT_MODEL_BASE_URL", base_url),
                ("AGENT_API_KEY", api_key),
            ) if not value
        ]
        if missing:
            raise ConfigError("缺少配置项 " + ", ".join(missing))

        try:
            url = urlsplit(base_url)
            url.port  # Validate the port if present.
        except ValueError:
            raise ConfigError("AGENT_MODEL_BASE_URL 格式无效") from None

        if (url.scheme not in ("http", "https") or not url.hostname
                or url.username is not None or url.query or url.fragment):
            raise ConfigError("AGENT_MODEL_BASE_URL 必须是有效的 HTTP(S) 基础地址")

        return cls(model=model, base_url=base_url, api_key=api_key)
