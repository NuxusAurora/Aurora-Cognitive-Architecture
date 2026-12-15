"""Bounded habit reports and dated activities for the standalone reader."""
from datetime import date
import re

from .domain import Claim, Question, clean
from .personal import PERSONAL_KEYS, PRONOUNS, personal_question, question_line


MIN_REPEAT_DAYS = 3
LIVE_KEYS = PERSONAL_KEYS + tuple((actor, "习惯") for actor in PRONOUNS.values())
_WHO = r"(我们|我|你)"
_WHEN = r"(?:每天|每日|每晚|每早|每周[一二三四五六日天末]?|每个周末|每个月|经常|通常|平时)"
DAY_PART = r"(?:早上|清晨|上午|中午|下午|傍晚|晚上|睡前|饭后|起床后|下班后)?"
ACTION = (r"(?:跑步|晨跑|夜跑|散步|游泳|骑车|骑行|爬山|健身|瑜伽|冥想|读书|看书|阅读|写日记|练琴|"
           r"练字|打球|打篮球|打羽毛球|踢足球|下棋|下围棋|画画|喝咖啡|喝茶|喝水|早起|早睡|复盘|"
           r"学英语|听音乐|听播客|背单词|写代码|运动|遛狗|做饭|做早餐|看电影)")
_HABIT = re.compile(
    rf"{_WHO}(?:现在|已经)?(不再|不)?(习惯于?|有个习惯是|的习惯是)?({_WHEN})?(?:都?在)?({DAY_PART})(?:都|会|都会)?"
    rf"(?:一起)?(?:去)?({ACTION})(?:了)?")
_DATE = r"(?:[0-9]{4}年[0-9]{1,2}月[0-9]{1,2}日|[0-9]{4}-[0-9]{2}-[0-9]{2})"
DAY = rf"(?:{_DATE}|今天|昨天|前天|上周[一二三四五六日天]?|周[一二三四五六日天])"
_ACTIVITY = re.compile(
    rf"(?:({DAY}){_WHO}|{_WHO}({DAY}))({DAY_PART})(?:一起)?(?:去)?"
    rf"({ACTION}|跑了(?:步|[一二两三四五六七八九十百千0-9]+公里))了?")
_OUTING = re.compile(rf"{_WHO}({DAY}){DAY_PART}(?:一起)?(?:去)?(?:看了|参观了|参加了|去了).+")
_ASK = re.compile(rf"{_WHO}(?:现在|平时|还)?(?:有什么习惯|有哪些习惯|的习惯是什么|习惯做什么|经常做什么|常做什么)")
_ORDINAL = re.compile(rf"{_WHO}(第一次|最早|上上次|最近[一二三四五两1-5]次)(?:一起)?(?:都)?做[了过]什么")
_TOPIC = re.compile(rf"{_WHO}(?:有)?哪些(?:关于|和)(.+?)(?:的|有关的)经历")
_NUM = dict(zip("一二三四五两", (1, 2, 3, 4, 5, 2)))


def _habit(line):
    match = _HABIT.fullmatch(line)
    if not match:
        return None
    who, negative, explicit, cadence, part, action = match.groups()
    if not (explicit or cadence or negative == "不再"):
        return None
    return Claim(PRONOUNS[who], "习惯", (cadence or "") + part + action, not negative)


def absolute_day(day):
    if re.fullmatch(_DATE, day):
        return date(*map(int, re.findall(r"[0-9]+", day)))
    return None


def _activity(line):
    match = _ACTIVITY.fullmatch(line)
    if not match:
        return None
    before, actor, other, after, part, action = match.groups()
    day = before or after
    try:
        absolute = absolute_day(day)
    except ValueError:
        return None
    if day.startswith("周") and "了" not in line:
        return None
    return PRONOUNS[actor or other], absolute, part + ("跑步" if action.startswith("跑了") else action)


def join_leading_date(line):
    return re.sub(rf"^({_DATE})[，,]\s*(?=我|你)", r"\1", line)


def routine_claim(line):
    activity = _activity(line)
    outing = _OUTING.fullmatch(line)
    if outing:
        try:
            absolute_day(outing[2])
        except ValueError:
            return None
        return Claim(PRONOUNS[outing[1]], "经历", line)
    return Claim(activity[0], "经历", line) if activity else _habit(line)


def revise_habits(reports, value, positive):
    """Stopping an activity cancels its schedules. Resuming one doesn't restore the others."""
    general_stop = not positive and re.fullmatch(ACTION, value)
    revised = []
    for name, active in reports:
        if name == value:
            revised.append((name, positive))
        elif general_stop and name.endswith(value):
            revised.append((name, False))
        elif positive and not active and re.fullmatch(ACTION, name) and value.endswith(name):
            continue
        else:
            revised.append((name, active))
    if not any(name == value for name, _ in reports):
        revised.append((value, positive))
    return revised


def routine_question(text):
    line = question_line(text)
    match = _ASK.fullmatch(line)
    if match:
        return Question(PRONOUNS[match[1]], "习惯")
    if clean(text).endswith("吗") or text.rstrip().endswith(("?", "？")):
        habit = _habit(re.sub(r"^(我们|我|你)(?:现在)?还", r"\1", line.removesuffix("吗")))
        if habit and habit.positive:
            return Question(habit.subject, habit.relation, habit.value)
    match = _ORDINAL.fullmatch(line) or _TOPIC.fullmatch(line)
    if match:
        return Question(PRONOUNS[match[1]], "经历")
    return personal_question(text)


def select_events(text, values):
    line = question_line(text)
    topic = _TOPIC.fullmatch(line)
    if topic:
        return [pair for pair in values if topic[2].casefold() in pair[0].casefold()]
    ordinal = _ORDINAL.fullmatch(line)
    if ordinal:
        if ordinal[2] == "上上次":
            return values[-2:-1]
        if ordinal[2].startswith("最近"):
            n = ordinal[2][2]
            return values[-(_NUM[n] if n in _NUM else int(n)):]
        return values[:1]
    return values[-1:] if "上次" in text or "最近" in text else values


def habit_findings(question, reports, events):
    """Only explicit reports answer yes/no. Repetition is evidence, never a new fact."""
    base = {"subject": question.subject, "relation": "习惯"}
    for value, positive in reports:
        if (value == question.target if question.target else positive):
            yield {**base, "kind": "learned", "value": value, "positive": positive}
    if question.target:
        return
    days, evidence = {}, {}
    for value, positive in events:
        item = _activity(value)
        if item and positive and item[0] == question.subject and item[1]:
            days.setdefault(item[2], set()).add(item[1])
            evidence.setdefault(item[2], []).append(value)
    for activity, dates in days.items():
        if len(dates) >= MIN_REPEAT_DAYS and not any(name.endswith(activity) or activity.endswith(name) for name, _ in reports):
            yield {"subject": question.subject, "relation": "经历", "kind": "repeated_activity",
                   "value": activity, "positive": True,
                   "days": [day.isoformat() for day in sorted(dates)], "evidence": evidence[activity]}
