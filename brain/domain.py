"""Structured observations, a bounded Chinese input grammar, and replay cues."""
from dataclasses import dataclass
import math
import re


def clean(text):
    return text.strip().strip("。！？?!；; ").strip()


def entity(text):
    text = clean(text)
    return "用户" if text in {"我", "用户", "本人"} else text


def unit(number, name):
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return number


@dataclass(frozen=True)
class Claim:
    subject: str
    relation: str
    value: str
    positive: bool = True

    def __post_init__(self):
        if not all(s.strip() for s in (self.subject, self.relation, self.value)):
            raise ValueError("A claim needs a subject, relation and value")

    @property
    def slot(self):
        # Preferences are multi-valued; exclusive attributes change as a whole.
        return (self.subject, self.relation, self.value if self.relation == "喜欢" else "")


def parse_claim(text):
    line = clean(text)
    if ("？" in text or "?" in text or not line or
            re.search(r"[。！!\n]|什么|是否|可能|也许|据说|听说|如果|大概|吗$", line)):
        return None
    match = re.fullmatch(r"(.+?)(不再喜欢|不喜欢|喜欢|爱玩|讨厌)(.+)", line)
    if match:
        who, verb, value = match.groups()
        return Claim(entity(who), "喜欢", clean(value), verb in {"喜欢", "爱玩"})
    match = re.fullmatch(r"(.+?)(?:属于|是一种|是一款)(.+)", line)
    if match:
        return Claim(entity(match[1]), "类别", clean(match[2]))
    match = re.fullmatch(r"(.+?)的([^的]{1,12}?)是(.+)", line)
    if match:
        return Claim(entity(match[1]), clean(match[2]), clean(match[3]))
    return None


@dataclass(frozen=True)
class Question:
    subject: str
    relation: str
    target: str = ""
    association: bool = False


def parse_question(text):
    line = clean(text)
    match = re.fullmatch(r"(.+?)(?:可能)?喜欢(?:什么|哪些|哪种|哪款)(.*)", line)
    if match:
        return Question(entity(match[1]), "喜欢", association=any(
            t in match[2] for t in ("类型", "种类", "类别")))
    match = re.fullmatch(r"(.+?)(?:还)?喜欢(.+?)吗", line)
    if match:
        return Question(entity(match[1]), "喜欢", clean(match[2]))
    match = re.fullmatch(r"(.+?)(?:属于什么(?:类型|类别)|是什么类型.*)", line)
    if match:
        return Question(entity(match[1]), "类别")
    match = re.fullmatch(r"(.+?)的(.+?)是(?:什么|哪个|哪一个)", line)
    if match:
        return Question(entity(match[1]), clean(match[2]))
    return None


def training_cues(subject, relation):
    if relation == "喜欢":
        return [f"{subject}喜欢什么？", f"{subject}爱玩什么游戏？", f"说说{subject}的喜好。",
                f"哪一款是{subject}偏爱的？", f"{subject}的偏好是什么？"]
    if relation == "类别":
        return [f"{subject}属于什么类别？", f"{subject}是哪种类型？", f"说说{subject}的分类。",
                f"怎样给{subject}归类？", f"{subject}是什么类型的游戏？"]
    return [f"{subject}的{relation}是什么？", f"说说{subject}的{relation}。",
            f"关于{subject}，请给出{relation}。", f"{subject}对应哪个{relation}？"]


def validation_cue(subject, relation):
    if relation == "喜欢":
        return f"请问{subject}平常喜欢哪一款？"
    if relation == "类别":
        return f"请问{subject}的类别是什么？"
    return f"请问{subject}使用的{relation}是什么？"


def trusted_source(origin, confidence):
    return origin in {"user", "reviewed"} and confidence >= 0.65


@dataclass(frozen=True)
class Episode:
    id: int
    text: str
    source: str
    origin: str
    occurred: float
    recorded: float
    confidence: float
    importance: float
    claim: Claim | None

    @property
    def trusted(self):
        return self.claim is not None and trusted_source(self.origin, self.confidence)


def current_support(episodes, *, separate_experiences=False):
    """Keep corroborating observations since the last change of value or polarity."""
    support = {}
    for event in sorted(episodes, key=lambda e: (e.occurred, e.id)):
        if event.trusted:
            key = event.claim.slot
            if separate_experiences and event.claim.relation == "经历":
                # Even identical reports can describe two different occasions.
                key = (event.claim.subject, event.claim.relation, event.id)
            previous = support.get(key)
            if previous and previous[-1].claim == event.claim:
                previous.append(event)
            else:
                support[key] = [event]
    return support


def current_facts(episodes):
    return {slot: evidence[-1] for slot, evidence in current_support(episodes).items()}
