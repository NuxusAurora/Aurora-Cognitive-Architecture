"""Preserve the qualifier the speaker supplied. No dictionary of games or foods."""
import re

from .domain import Question
from .personal import question_line
from .routines import LIVE_KEYS


PREFERENCES = ("用户", "喜欢")
QUALIFIERS = ("用户", "偏好限定")
DENSE_KEYS = LIVE_KEYS + (QUALIFIERS,)
# v4 uses additional learned addresses. Existing v1–v3 coordinates never move.
LEARNER = ("ACA", "学习主体")
DECISIONS = ("用户", "服务经历")
RECEIPTS = ("ACA", "写入回执")
SERVICE_KEYS = DENSE_KEYS + (LEARNER, DECISIONS, RECEIPTS)
PREFERENCE = re.compile(
    r"我(?:现在|最近|平时|一直|目前)?(?:最|特别|很|也|还)?"
    r"(不再喜欢|不喜欢|喜欢|爱玩|偏爱|讨厌)(玩的游戏是|的(?:游戏|水果|食物|饮料|书|电影)是|玩(?!具|偶|家|笑|法|意))?(.+)")
_PLAYING = re.compile(r"我(?:还)?喜欢玩(?!具|偶|家|笑|法|意)(.+?)吗")
_CATEGORY = re.compile(r"我(?:最|最近|现在)?喜欢(?:玩)?的(.+?)是(?:什么|哪款|哪个)")


def qualifier(line):
    match = PREFERENCE.fullmatch(line)
    if not match:
        return ""
    if match[1] == "爱玩" or match[2] == "玩":
        return "玩"
    return match[2].split("的")[-1][:-1] if match[2] else ""


def qualified_question(line):
    playing = _PLAYING.fullmatch(line)
    if playing:
        return Question(*PREFERENCES, target=playing[1])
    if _CATEGORY.fullmatch(line):
        return Question(*PREFERENCES)
    return None


def requested_category(text):
    line = question_line(text).removesuffix("呢")
    if _PLAYING.fullmatch(line):
        return "游戏"
    match = re.fullmatch(r"(?:我|用户|本人|你|我们|ACA)(?:平时|最|最近|现在|可能)?(?:喜欢|偏爱|爱)(玩)?"
                         r"(?:什么|哪些|哪款|哪种)(.*)", line)
    if match:
        return match[2] or ("游戏" if match[1] else "")
    match = _CATEGORY.fullmatch(line)
    return match[1] if match else ""


def revise_qualifiers(values, edit):
    if not edit.forget and not edit.qualifier:
        return values
    marker = (edit.qualifier + "/" + edit.value, True)
    if not edit.forget and marker in values:
        return values
    kept = [pair for pair in values if edit.value and pair[0].partition("/")[2] != edit.value]
    if not edit.forget:
        kept.append(marker)
    return kept


def qualifier_map(markers):
    return {marker.partition("/")[2]: marker.partition("/")[0] for marker, valid in markers if valid}


def qualified(values, category, markers, target):
    allowed = {"游戏", "玩"} if category == "游戏" else {category}
    evidence = qualifier_map(markers)
    return {value: evidence[value] for value, positive in values
            if (positive or value == target) and evidence.get(value) in allowed}
