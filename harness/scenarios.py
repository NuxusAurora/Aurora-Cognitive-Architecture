"""Portable, offline regression cases. A probe asserts an exact decoded value and polarity."""
from dataclasses import asdict, dataclass

from .contracts import Problem, fields, string


@dataclass(frozen=True)
class Step:
    text: str
    event: str
    value: str | None = None
    positive: bool = True
    relation: str | None = None


@dataclass(frozen=True)
class Scenario:
    key: str
    name: str
    detail: str
    steps: tuple[Step, ...]

    def describe(self):
        return asdict(self)


SCENARIOS = (
    Scenario("correction", "更正与撤销", "昵称改变后，检查新值和回退结果。", (
        Step("我的昵称是小禾。", "learned"),
        Step("我的昵称是什么？", "query", "小禾", relation="昵称"),
        Step("我的昵称是小河。", "learned"),
        Step("我的昵称是什么？", "query", "小河", relation="昵称"),
        Step("/撤销", "undone"),
        Step("我的昵称是什么？", "query", "小禾", relation="昵称"),
    )),
    Scenario("preferences", "否定与遗忘", "验证否定偏好，忘记一项时保留另一项。", (
        Step("我喜欢围棋，我也喜欢折纸。", "learned"),
        Step("我不再喜欢围棋了。", "learned"),
        Step("我还喜欢围棋吗？", "query", "围棋", False, "喜欢"),
        Step("/忘记 我喜欢围棋", "forgotten"),
        Step("我还喜欢围棋吗？", "query"),
        Step("我喜欢什么？", "query", "折纸", relation="喜欢"),
    )),
    Scenario("association", "关联回忆", "用两段经历找出共同地点。", (
        Step("我和小林在西湖跑步。", "learned"),
        Step("我和阿宁在西湖散步。", "learned"),
        Step("小林和阿宁有什么共同点？", "query", "西湖", relation="地点"),
    )),
    Scenario("abstain", "未知与拒答", "不把猜测和未学过的信息记成事实。", (
        Step("我的昵称是什么？", "query"),
        Step("我可能喜欢苹果。", "ignored"),
        Step("我喜欢什么？", "query"),
        Step("我喜欢围棋。", "learned"),
        Step("我的家乡是什么？", "query"),
    )),
)


def custom_case(raw):
    """A browser-supplied case can write only to its own temporary learner."""
    fields(raw, "name", "lessons", "question", "expected", "negative")
    name = string(raw.get("name", "自定义评测"), "用例名称", 40)
    lessons = raw.get("lessons")
    if not isinstance(lessons, list) or len(lessons) > 12:
        raise Problem("每个用例最多提供 12 条学习材料。")
    steps = []
    for lesson in lessons:
        lesson = string(lesson, "学习材料", 300)
        if lesson.startswith("/") or "\n" in lesson or "\r" in lesson:
            raise Problem("学习材料每条只接受一行陈述。")
        steps.append(Step(lesson, "learned"))
    question = string(raw.get("question"), "问题", 300)
    expected = string(raw.get("expected", ""), "期望值", 300, optional=True)
    negative = raw.get("negative", False)
    if type(negative) is not bool or (not expected and negative):
        raise Problem("否定偏好需要填写期望值。")
    steps.append(Step(question, "query", expected or None, not negative))
    return Scenario("custom", name, "在新的临时记忆上核对。", tuple(steps))


def select_cases(selection):
    if isinstance(selection, dict):
        return (custom_case(selection),)
    if selection == "all":
        return SCENARIOS
    for case in SCENARIOS:
        if selection == case.key:
            return (case,)
    raise Problem("请选择有效的评测用例。")
