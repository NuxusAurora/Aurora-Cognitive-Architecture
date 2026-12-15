"""Bounded Chinese question routing. This module sees names and field types, never values or evidence."""
import re

from .domain import parse_question


FIELD_WORDS = {
    "喜欢": ("喜欢", "偏好", "偏爱", "偏好的", "喜好", "好恶", "中意", "爱玩", "钟爱", "最爱", "喜爱",
           "讨厌", "兴趣", "爱好", "口味", "反感", "热衷"),
    "代号": ("代号", "呼号", "代称", "别称", "行动编号", "识别", "联络", "通讯", "通信", "电台",
           "无线电", "呼叫", "暗号", "称谓", "化名"),
    "驻地": ("驻", "执勤", "值守", "基地", "营区", "落脚", "常在", "工作地点", "工作地址", "办公地点"),
    "类别": ("类别", "类型", "分类", "归类", "种类", "归入", "哪一类", "哪类"),
}
# Boundaries around a written name in common Chinese questions. Exclude the extra
# surname/given-name character when a new longer name contains an old one.
FOLLOW = frozenset("的是有平常通日时喜欢爱怎偏还不最对应在曾任值每派用使会将跟和与被领处该要为何又驻哪所做随学选玩担能想去已正惯通常记叫需受负长往当")
HAN = re.compile(r"[\u3400-\u9fff]")
LEADING_WORD = frozenset("给向问关于为对把找查替和与说是叫请到从由让访如")


def _complete_name(text, name):
    start = -1
    while (at := text.find(name, start + 1)) >= 0:
        start = at
        prefix = text[:at]
        if (prefix and HAN.fullmatch(prefix[-1]) and prefix[-1] not in LEADING_WORD
                and (len(prefix) == 1 or not HAN.fullmatch(prefix[-2]))):
            continue
        after = text[at + len(name):]
        if (len(after) < 2 or not HAN.fullmatch(after[0]) or after[0] in FOLLOW
                or (HAN.fullmatch(after[1]) and after[1] not in FOLLOW)):
            # One final unexpected Han character before punctuation can extend the name too.
            if len(after) == 1 and HAN.fullmatch(after[0]) and after[0] not in FOLLOW:
                continue
            return True
    return False


def subject_key(text, subjects):
    present = {s for s in subjects if _complete_name(text, s)}
    longest = {s for s in present if not any(s != other and s in other for other in present)}
    if len(longest) == 1:
        return next(iter(longest))
    if not longest and "用户" in subjects:
        parsed = parse_question(text)
        if parsed and parsed.subject == "用户":
            return "用户"
    return None


def relation_keys(text, relations):
    explicit = {r for r in relations if r in text}
    return explicit | {r for r in relations if any(word in text for word in FIELD_WORDS.get(r, ()))}
