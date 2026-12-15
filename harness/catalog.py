"""Declarative shortcuts to public ACA commands. No command execution or imports from the UI."""
from dataclasses import asdict, dataclass

from .contracts import Problem


@dataclass(frozen=True)
class Tool:
    key: str
    name: str
    detail: str
    command: str
    group: str = "all"
    changes: bool = False
    action: str = "运行"


TOOLS = (
    Tool("inquire", "主动求证", "从已有观察中，挑一个值得补充的问题。", "/探索", "standard", action="开始求证"),
    Tool("challenge", "主动证伪", "找出一项可疑判断，请你核实。", "/证伪", "standard", action="开始核实"),
    Tool("why", "查看依据", "解释上一轮选题或个人选择。", "/为什么", action="查看"),
    Tool("skip", "换个问题", "跳过本次求证，保留已有记忆。", "/跳过", "standard", action="换题"),
    Tool("stop", "结束求证", "停止当前提问，不再等候你的回答。", "/停止", "standard", action="结束"),
    Tool("compact", "压缩权重", "校验全部记忆，仅在新文件更小时替换。", "/压缩", "standard", True, "压缩"),
    Tool("progress", "查看进度", "从个人记录中整理项目进展。", "/进度", "personal", action="查看"),
    Tool("next", "下一步", "查看尚未验证的事项。", "/下一步", "personal", action="查看"),
    Tool("preferences", "回答偏好", "核对个人回答风格。", "/偏好", "personal", action="核对"),
    Tool("undo", "撤销更新", "回到最近一次写入前的版本，只能回退一步。", "/撤销", changes=True, action="撤销"),
)


def tools_for(config):
    if config.read_only:
        return []
    group = "personal" if config.personal else "standard"
    return [asdict(tool) for tool in TOOLS if tool.group in ("all", group)]


def find_tool(config, key):
    for tool in tools_for(config):
        if tool["key"] == key:
            return tool
    raise Problem("当前记忆空间不支持这项工具。")


def confirmed_commands(config):
    # A personal request can wrap a modifying command. Confirm the complete envelope.
    commands = {"/忘记", "/忘表达", "/撤销", "/压缩", "/请求", "/补录"}
    commands.update(tool["command"].split(maxsplit=1)[0] for tool in tools_for(config) if tool["changes"])
    return sorted(commands)
