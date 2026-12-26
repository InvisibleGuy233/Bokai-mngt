from . import ToolError, ToolSpec


class GetWeather:
    spec = ToolSpec(
        name="get_weather",
        description="返回指定地点的固定天气示例。用户询问天气时调用，最终答复保留地点名称。",
        parameters={
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "用户提到的地点，例如温州"},
            },
            "required": ["location"],
            "additionalProperties": False,
        },
    )

    def run(self, args: dict[str, object]) -> str:
        location = args.get("location")
        if args.keys() != {"location"} or not isinstance(location, str) or not location.strip():
            raise ToolError("get_weather 需要且只接受非空字符串参数 location")

        return f"{location.strip()}今天天气真不错"
