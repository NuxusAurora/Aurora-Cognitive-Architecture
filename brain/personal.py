"""Bounded personal observations and questions. No model, network or database access."""
import re

from .domain import Claim, Question, clean, parse_claim, parse_question


# An unrecognized assertion is never treated as a memory by default.
_FIELDS = frozenset(("名字", "姓名", "昵称", "生日", "职业", "住址", "家乡", "宠物", "朋友", "搭档",
                     "代号", "驻地", "工作地点", "目标", "计划", "约定"))
PRONOUNS = {"我": "用户", "我们": "我们", "你": "ACA"}
_ACTORS = {**PRONOUNS, "本人": "用户", "用户": "用户", "ACA": "ACA", "我和你": "我们", "你和我": "我们"}
# The complete question space is fixed by the grammar, never by an individual's answers.
PERSONAL_KEYS = tuple((who, field) for who in sorted(set(_ACTORS.values()))
                      for field in sorted(_FIELDS | {"喜欢", "经历"}))
_TIME = r"(?:刚才|刚刚|昨天|今天|前天|上次|上周|上个月|去年|曾经)?(?:早上|上午|中午|下午|傍晚|晚上)?"
_EVENT = re.compile(
    rf"{_TIME}(我和你|你和我|我们|我|你|ACA){_TIME}(?:一起)?"
    r"(?:去|见到|遇到|参加|收到|完成|决定|约好|约定|讨论|聊|测试|调试|修复|解决|帮助|纠正|做|帮我.{0,16}?)[了过].+")
_EVENT_QUERY = re.compile(
    r"(?:上次|最近)?(我和你|你和我|我们|我|你|ACA)(?:上次|最近)?(?:一起)?(?:都)?"
    r"(?:做过什么|做了什么|经历过什么|经历了什么|有什么经历|有哪些经历|的经历是什么)")
_DETAIL = re.compile(r"(我|本人|用户|你|ACA|我们)(?:的)?(.+?)(?:是什么|是哪个|是谁|叫什么|是什么名字|是多少|呢)")
_PREFERENCE = re.compile(r"(?:我|用户|本人)(?:平时|最|最近|现在)?(?:喜欢玩?|爱玩|偏爱)(?:什么|哪些|哪种|哪款).*")
_QUESTION = re.compile(r"[?？\n]|什么|哪里|哪[个些种款]|如何|怎么|多少|是否|吗$|呢$|是谁")


def personal_claim(text):
    line = clean(text)
    if not line or _QUESTION.search(text.strip()) or _QUESTION.search(line) or re.search(r"[。；;！!]", line):
        return None
    event = _EVENT.fullmatch(line)
    if event:
        # Record a report of an interaction, not a proposition embedded in it.
        return Claim(_ACTORS[event[1]], "经历", line)
    claim = parse_claim(text)
    if claim and claim.subject in _ACTORS and claim.relation in _FIELDS | {"喜欢"}:
        return Claim(_ACTORS[claim.subject], claim.relation, claim.value, claim.positive)
    return None


def admit(text, claim, origin):
    parsed = personal_claim(text)
    if origin not in {"user", "reviewed"} or parsed is None or (claim is not None and parsed != claim):
        raise ValueError("未保存。纯记忆模式只记录可识别的个人信息、偏好和经历。")
    return parsed


def question_line(text):
    line = clean(text).removeprefix("请问").lstrip("，, ")
    if line.startswith(("你还记得", "你记得", "还记得")):
        return line.split("记得", 1)[1].lstrip("，, ").removesuffix("吗")
    return line


def personal_question(text):
    line = question_line(text)
    event = _EVENT_QUERY.fullmatch(line)
    if event:
        return Question(_ACTORS[event[1]], "经历")
    if line in {"我叫什么", "我叫什么名字", "我是谁", "你叫什么", "你叫什么名字"}:
        return Question(_ACTORS[line[0]], "名字")
    if re.fullmatch(r"我(?:现在)?住在?(?:哪里|哪儿|哪)", line):
        return Question("用户", "住址")
    if re.fullmatch(r"我(?:的)?老家在(?:哪里|哪儿|哪)", line):
        return Question("用户", "家乡")
    if re.fullmatch(r"我(?:最)?喜欢(?:玩)?的游戏是(?:什么|哪款|哪个)", line):
        return Question("用户", "喜欢")
    parsed = parse_question(line)
    if parsed and parsed.subject in _ACTORS and parsed.relation in _FIELDS | {"喜欢", "经历"}:
        return Question(_ACTORS[parsed.subject], parsed.relation, parsed.target)
    if _PREFERENCE.fullmatch(line):
        return Question("用户", "喜欢")
    detail = _DETAIL.fullmatch(line)
    if detail and detail[2] in _FIELDS:
        return Question(_ACTORS[detail[1]], detail[2])
    return None
