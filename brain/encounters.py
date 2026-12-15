"""Typed cues derived from the user's own interactions. No persistent index."""
from dataclasses import dataclass
from datetime import date
import re

from .content_codec import END
from .routines import ACTION, DAY, DAY_PART, absolute_day


EVENTS = ("用户", "经历")
PERSON, PLACE, ACTIVITY = "同行人", "地点", "活动"
Cue = tuple[str, str]
NAME = r"[\u4e00-\u9fffA-Za-z0-9·]{1,16}?"
NAMED_ACTIVITY = rf"(?:玩|参加)了?《{NAME}》"
ASK_ACTIVITY = rf"(?:{ACTION}|{NAMED_ACTIVITY}|(?:玩|参加){NAME})"
_PERSON = rf"(?:和|跟|与)({NAME})(?:今天|昨天|前天|上周[一二三四五六日天]?)?(?:一起)?"
_PLACE = rf"(?:在|去了?|到)({NAME})(?:一起)?"
_WHEN = rf"(?:(?P<before>{DAY})我|我(?P<after>{DAY})?){DAY_PART}"
_MEETING = re.compile(
    rf"{_WHEN}(?:{_PERSON}(?:{_PLACE})?|{_PLACE}(?:{_PERSON})?)({ACTION}|{NAMED_ACTIVITY})了?")
_VISIT = re.compile(rf"{_WHEN}{_PERSON}(?:去了|去过|到了)({NAME})")
_AMBIGUOUS = re.compile(
    r"一起|和|跟|与|在|打算|准备|计划|想去|想要|想和|明天|下周|本来|本打算|没有|从没|从未|没去|没再|没能"
    r"|不再|不会|不要|不能|不去|拒绝|取消|建议|希望|据说|应该|可能|如果|假设|将要|或许|要去|说过"
    r"|约好|约定|说好|答应|承诺|明年|下个?月|下个?星期|后天|将来|以后|今天|昨天|前天|上周"
    r"|别去|能否|经常|每天|平时|通常|有时|是不是|谁|哪里|哪儿|[吗呢吧]$")


@dataclass(frozen=True)
class Encounter:
    text: str
    day: date | None
    person: str
    place: str
    action: str

    def cues(self):
        return tuple((kind, name) for kind, name in (
            (PERSON, self.person), (PLACE, self.place), (ACTIVITY, self.action)) if name)


def action_label(action):
    return action.replace("了《", "《").replace("《", "").replace("》", "")


def encounter(line):
    match = _MEETING.fullmatch(line)
    if match:
        first, second, who, where, other_place, other_who, action = match.groups()
        person, place = who or other_who or "", where or other_place or ""
    else:
        match = _VISIT.fullmatch(line)
        if not match:
            return None
        first, second, person, place = match.groups()
        action = ""
    if person in {"我", "他", "她", "他们", "她们", "你", "你们", "别人", "大家", "朋友", "某人"}:
        return None
    if place in {"这", "那", "这里", "那里", "这儿", "那儿", "某地"}:
        return None
    if any(_AMBIGUOUS.search(s) or s.endswith(("不", "没", "想", "要", "将", "会", "能", "别"))
           for s in (person, place)):
        return None
    try:
        day = absolute_day(first or second or "")
    except ValueError:
        return None
    if (first or second or "").startswith("周") and "了" not in line:
        return None
    return Encounter(line, day, person, place, action_label(action))


def indexed_events(values):
    for i, (text, positive) in enumerate(values):
        event = encounter(text) if positive else None
        if event:
            yield i, event


def cue_targets(values):
    """Each typed cue predicts the ordered page-local positions of its evidence."""
    targets = {}
    for i, event in indexed_events(values):
        for cue in event.cues():
            targets.setdefault(cue, []).extend(i.to_bytes(2, "little"))
    for symbols in targets.values():
        symbols.append(END)
    return targets


def verified_events(cue, values, symbols):
    """Require the network response and its underlying observations to agree exactly."""
    expected = {i: event for i, event in indexed_events(values) if cue in event.cues()}
    if not expected:
        return []
    if not symbols or symbols[-1] != END or len(symbols) != 2 * len(expected) + 1:
        return None
    if any(b > 255 for b in symbols[:-1]):
        return None
    positions = [symbols[i] + 256 * symbols[i + 1] for i in range(0, len(symbols) - 1, 2)]
    if positions != list(expected):
        return None
    return [expected[i] for i in positions]
