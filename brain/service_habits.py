"""Service choices are evidence for a question, not consent to a standing default."""
from collections import defaultdict
from datetime import date, timedelta
import re

from .domain import clean
from .routines import MIN_REPEAT_DAYS
from .service_records import Change, OPTIONS, resolve


_DAY = 86_400_000_000  # UTC microseconds
_NO_CONSENT = re.compile(
    r"可能|也许|假设|如果|听说|模拟|例如|比如|据说|好像|似乎|他|她|同事|朋友|客户|系统|自动|"
    r"已经展示|显示了|给我看了|提示了|它|上次|默默|没选|没看|不要记|别记|不想|未确认|未选择|"
    r"代替|说过|曾经|以前|用户|模型|[?？“”\"「」'\n]|吗$|呢$|什么情况|为什么|是否|"
    r"(?:你|您)(?:一直|习惯|总是|经常|每次都|之前|已经|刚才)|别忘|不要忘|不想停止")
_PRIORITY = r"先|优先|开头|打头|最初|开篇|第一|最前|头一|排头|开场|起头|前面|前头|首位|首项"
_FRONT = re.compile(_PRIORITY + r"|从.+开始")
_REPORT = re.compile(r"简报|报告|周报|日报|回顾|汇报|复盘|进展|这次|今天|本轮|查(?:看|阅)?|看|读|列|呈现|显示|给|展示|讲|听|说|放|排|报|选择?|发|浏览|摆|开始|打头|开头|开场|前面|知道|了解|瞧|概括|总结|汇总|介绍|简述")
_CHANGE = re.compile(r"改动|更改|变更|修改|变化|更新|改了|改过|改哪些|变动|调整|改了些|改了啥|有何变化|改的|改了什么")
_SUMMARY = re.compile(r"摘要|概括|概述|概要|概览|汇总|总览|提要|简要|简述|简报|总结|小结|一览|要点|大概|简讯|梗概|大意|速览|简短|概况|简表|重点|改了什么|改了哪些|改了啥|改了些|变了什么")
_FAILURE = re.compile(r"失败|未通过|没过|没有通过|没通过|未过|出错|报错|未成功|没有?成功|错误项|不通过|未达标|挂掉|挂了|异常项|有问题的")
_STOP = re.compile(r"取消|停止|撤销|撤回|不再|不要再|清除|忘记|忘掉|去掉")
_STANDING = re.compile(r"以后|今后|往后|每次|默认|一直|习惯于|习惯是|总是")
_CHOICE_WORDS = re.compile("|".join((
    _PRIORITY, _CHANGE.pattern, _SUMMARY.pattern, _FAILURE.pattern,
    _STANDING.pattern, _STOP.pattern, _REPORT.pattern,
    r"从|跟我|我|你|请|想|要|希望|需要|想要|只|更|能|让|帮|麻烦|把|将|给|都|先|来|一下|一遍|一眼|"
    r"这回|这一回|本次|本周|今日|现在|本轮|本日|的|了|吧|啊|有哪些|哪些|什么|怎么|哪里|出|出来|"
    r"几个|哪几|哪|几|所有|各|一|份|条|个|块|些|到|在|有|用|为|成|排|作|前|面|最|边|上|以|"
    r"内容|部分|那|组|情况|列表|清单|段|栏|位|项|目|测试|任务|用例|检查|结果|记录|条目|"
    r"置顶|放在|排到|简报|顺序|惯例|习惯|选择|这项|这个|讲讲|告诉|说说|读读|看看|[，,:： ]")))
_YES = {"确认", "确认习惯", "是", "是的", "好", "好的", "可以", "同意", "就这样", "记住", "确认采用", "对", "对的", "确定", "愿意", "是，以后都这样", "/确认"}
_NO = {"拒绝", "否", "不", "不必", "不是", "不要", "不用", "不用了", "先不用", "不同意", "不确认", "不要记住", "不需要", "/拒绝"}
_STOP_WORDS = {"停止", "停止询问", "停止这项习惯", "取消习惯", "不再使用这个习惯", "停用这个习惯", "/停止"}


def habit_reply(text):
    line = clean(text)
    if line in _YES:
        return True
    if line in _NO | _STOP_WORDS:
        return False
    return None


def option_for(text):
    summary = bool(_CHANGE.search(text) and _SUMMARY.search(text))
    failures = bool(_FAILURE.search(text))
    if summary == failures:
        return ""
    return "summary" if summary else "failures"


def choice(text, records, *, forget=False, explicit=False):
    line = clean(text)
    if (not line or len(line) > 100 or _NO_CONSENT.search(text.strip()) or _NO_CONSENT.search(line)
            or line not in _STOP_WORDS and _CHOICE_WORDS.sub("", line)):
        return None
    option = option_for(line)
    if line in _STOP_WORDS or (forget and line in {"习惯", "这项习惯", "简报习惯"}):
        active = confirmed(records)
        option = active.scope if active else ""
    if not option or ("我不" in line and not _STOP.search(line)):
        return None
    if forget or _STOP.search(line):
        return Change("habit", option, option, positive=False, forget=forget or "忘" in line)
    if (not explicit and (not _FRONT.search(line) or not _REPORT.search(line))
            or re.search(r"不先|别先|不想|不要|没让|想象|并非|不喜欢|不需要|而不是|再看|还是|或者|然后|再给|同时|不希望|详细清单|明细", line)):
        return None
    if _STANDING.search(line):
        return Change("habit", option, option)
    return Change("choice", option, line)


def confirmed(records):
    """Find the latest explicit order first, then check if it is still in force."""
    rows = [r for r in records if r.kind == "habit"]
    replaced = {n for r in rows for n in r.replaces}
    # Filtering out stopped orders before sorting can resurrect an older
    # decision that arrived after the new one. An unrelated refusal is neutral.
    selected, conflict = resolve(r for r in rows if r.positive)
    if not selected or conflict or selected.number in replaced:
        return None
    current, conflict = resolve(r for r in rows if r.scope == selected.scope)
    return current if current and current.positive and not conflict else None


def days_for(records, option, now, *, window=30, exact=None):
    history = [r for r in records if r.kind == "habit" and r.scope == option]
    boundary = max((r.number for r in history), default=0)
    since = max((r.occurred for r in history if r.occurred is not None), default=None)
    by_day = defaultdict(list)
    today = now // _DAY
    for row in records:
        if (row.kind != "choice" or row.number <= boundary or row.occurred is None or row.occurred > now
                or (since is not None and row.occurred <= since)):
            continue
        day = row.occurred // _DAY
        if window is None or 0 <= today - day < window:
            by_day[day].append(row)
    evidence = {}
    for day, choices in sorted(by_day.items()):
        if {r.scope for r in choices} != {option}:
            continue
        relevant = [r for r in choices if exact is None or r.value == exact]
        if relevant:
            evidence[day] = relevant[0].number
    return evidence


def candidate(records, number, now, *, policy, window):
    if policy == "off":
        return None
    row = next((r for r in records if r.number == number and r.kind == "choice"), None)
    if not row or row.occurred is None:
        return None
    active = confirmed(records)
    if active and active.scope == row.scope:
        return None
    options = days_for(records, row.scope, now, window=window, exact=row.value if policy == "rules" else None)
    if len(options) < MIN_REPEAT_DAYS or number not in options.values():
        return None
    return row.scope, tuple(options.values())


def habit_status(records, now):
    lines = []
    selected = confirmed(records)
    if selected:
        lines.append("已确认，简报先看" + OPTIONS[selected.scope] + "。")
    for option, name in OPTIONS.items():
        days = days_for(records, option, now, window=None)
        if days:
            dates = "、".join((date(1970, 1, 1) + timedelta(days=d)).isoformat() for d in days)
            recent = len(days_for(records, option, now))
            lines.append(f"主动选择先看{name}共 {len(days)} 天，近 30 天内 {recent} 天（{dates}）。"
                         + ("" if selected and selected.scope == option else "尚未确认为习惯。"))
    return "\n".join(lines) or "尚无简报习惯。"


def briefing(body, selection):
    """Reorder only supplied sections. There is never an implicit tool or model call."""
    parts = [part.strip() for part in re.split(r"[｜|]", body)]
    names = ("概况", *OPTIONS.values())
    sections = {}
    for part in parts:
        match = re.fullmatch(r"(概况|改动摘要|失败项)[：:]\s*(.+)", part)
        if not match or match[1] in sections or not match[2].strip():
            return None
        sections[match[1]] = part
    if set(sections) != set(names):
        return None
    first = OPTIONS.get(selection, "概况")
    return "\n".join(sections[key] for key in (first, *(name for name in names if name != first)))
