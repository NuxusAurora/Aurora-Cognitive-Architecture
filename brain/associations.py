"""Project verified links or compare their evidence. Never write inferred facts."""
from dataclasses import dataclass
import re

from .concept_paths import concept_question
from .encounters import ACTIVITY, ASK_ACTIVITY, EVENTS, NAME, PERSON, PLACE, Cue, action_label, encounter
from .personal import question_line
from .preferences import qualified_question
from .profiles import profile_question
from .routines import routine_question


@dataclass(frozen=True)
class LinkQuestion:
    cue: Cue
    target: str
    other: str = ""
    usual: bool = False


def portable_question(text):
    line = question_line(text)
    pair = re.fullmatch(rf"({NAME})(?:和|与)({NAME})有什么(?:联系|关联|共同点)", line)
    if pair:
        return LinkQuestion((PERSON, pair[1]), "", other=pair[2])
    activity = re.fullmatch(rf"我(通常|经常|一般|常)?(和谁|跟谁|在哪里|在哪儿|在哪)(?:一起)?({ASK_ACTIVITY})", line)
    if activity:
        target = PLACE if activity[2].startswith("在") else PERSON
        return LinkQuestion((ACTIVITY, action_label(activity[3])), target, usual=bool(activity[1]))
    place = re.fullmatch(rf"我(?:和|跟)谁(?:一起)?去[过了]({NAME})", line)
    if place:
        return LinkQuestion((PLACE, place[1]), PERSON)
    person = re.fullmatch(rf"我(?:和|跟)({NAME})(?:一起)?(?:去[过了]哪[里儿]|去过哪些地方|做[过了]什么)", line)
    if person and person[1] != "你":
        return LinkQuestion((PERSON, person[1]), ACTIVITY if "做" in line else PLACE)
    at = re.fullmatch(rf"我在({NAME})做[过了]什么", line)
    if at:
        return LinkQuestion((PLACE, at[1]), ACTIVITY)
    return profile_question(text) or concept_question(line) or qualified_question(line) or routine_question(text)


def _by_kind(events, kind):
    grouped = {}
    for event in events:
        for label, name in event.cues():
            if label == kind:
                grouped.setdefault(name, []).append(event)
    return grouped


def _finding(kind, value, events, *, category="association", **extra):
    return {"kind": category, "subject": "用户", "relation": kind, "value": value,
            "positive": True, "evidence": list(dict.fromkeys(e.text for e in events)), **extra}


def _pattern(events, target, action, habits):
    if habits is None or (action, False) in habits:
        return None
    # A day with conflicting observations counts in the denominator but cannot vote.
    daily = {}
    for event in events:
        if event.day:
            daily.setdefault(event.day, set()).update(v for k, v in event.cues() if k == target)
    days = {d: names for d, names in daily.items() if names}
    if len(days) < 3:
        return None
    for name, evidence in _by_kind(events, target).items():
        supporting = sorted(d for d, names in days.items() if names == {name})
        if len(supporting) >= 3 and 4 * len(supporting) >= 3 * len(days):
            return _finding(target, name, [e for e in evidence if e.day in supporting],
                            category="pattern", action=action, observed_days=len(days),
                            days=[d.isoformat() for d in supporting])
    return None


def link_findings(model, question):
    left = model.linked(question.cue)
    if not left:
        return []
    if question.other:
        if question.other == question.cue[1]:
            return []
        right = model.linked((PERSON, question.other))
        if not right:
            return []
        links = []
        for kind in (PLACE, ACTIVITY):
            first, second = _by_kind(left, kind), _by_kind(right, kind)
            for value, evidence in first.items():
                if value in second:
                    links.append(_finding(kind, value, [evidence[0], second[value][0]], shared=True))
        return links
    if question.usual:
        pattern = _pattern(left, question.target, question.cue[1], model.read(("用户", "习惯")))
        return [pattern] if pattern else []
    return [_finding(question.target, name, events)
            for name, events in _by_kind(left, question.target).items()]


def emerging_patterns(original, candidate, edits):
    """Only announce newly supported regularities during a user report."""
    actions = set()
    for edit in edits:
        if edit.key == EVENTS and edit.positive and not edit.forget:
            event = encounter(edit.value)
            if event and event.day and event.action:
                actions.add(event.action)
    signals = []
    for action in sorted(actions):
        before = original.linked((ACTIVITY, action)) if original is not None else []
        after = candidate.linked((ACTIVITY, action))
        if not after:
            continue
        habits = candidate.read(("用户", "习惯"))
        for target in (PERSON, PLACE):
            new = _pattern(after, target, action, habits)
            if new:
                old = _pattern(before or [], target, action, habits)
                if not old or old["value"] != new["value"]:
                    signals.append(new)
    return signals
