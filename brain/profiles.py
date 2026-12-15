"""Keep direct observations separate from comparisons with other objects."""
from collections import Counter
from dataclasses import dataclass
import re

from .concept_paths import FEATURES, TOKEN, both_attributes, reports
from .domain import clean
from .personal import question_line


@dataclass(frozen=True)
class ProfileQuestion:
    target: str
    features: tuple[str, ...] = ()


def verified_sign(answer, target, feature):
    """Only an unambiguous, single, direct measurement may authorize a revision."""
    sign = {"observed": True, "checked_absent": False}.get(answer.get("reason"))
    findings = answer.get("findings", [])
    if sign is not None and answer.get("kind") == "answer" and len(findings) == 1:
        item, = findings
        if (item.get("kind") == "profile" and not item.get("hypothetical") and item.get("value") == target
                and item.get("present") == ([feature] if sign else [])
                and item.get("absent") == ([] if sign else [feature])
                and item.get("conflicts") == [] and item.get("unmeasured") == []):
            return sign
    raise ValueError("未能验证对象、属性及直接观测，已放弃本轮更新。")


def expected_profile(request, events):
    """Project the intended answer independently of a candidate's question routing."""
    if events is None:
        raise ValueError("经历无法可靠读出，已放弃本轮更新。")
    yes, _ = reports(events)
    no, _ = reports(events, absent=True)
    return profile_answer(request, yes, no, route="weights")


def verify_goal(answer, expected):
    """Check every requested sign, including unresolved ones, before publishing."""
    # Recall annotates the projection with the supporting episodes.
    plain = [{**item, "evidence": []} for item in answer["findings"]]
    if {**answer, "findings": plain} != expected:
        raise ValueError("重载后原问题的结论与查证不一致，已放弃本轮更新。")


def profile_question(text):
    line = question_line(text)
    view = re.fullmatch(rf"(?:《({TOKEN})》|({TOKEN}))整体像(?:谁|什么)", line)
    if view:
        return ProfileQuestion(view[1] or view[2])
    view = re.fullmatch(rf"《({TOKEN})》(?:有哪些特征|有哪些特点|有什么特点|有什么特别之处)", line)
    if view:
        return ProfileQuestion(view[1])
    if clean(text).endswith("吗"):
        pair = both_attributes(line.removesuffix("吗"))
        if pair:
            return ProfileQuestion(*pair)
        check = re.fullmatch(rf"《({TOKEN})》(?:有|会)({FEATURES})", line.removesuffix("吗"))
        if check:
            return ProfileQuestion(check[1], tuple(check[2].split("、")))


def _similarity(target, profiles, checks, trace):
    """Compare recurring attributes only. A long tail of one-offs cannot erase a match."""
    observed = {n: fs - checks.get(n, set()) for n, fs in profiles.items()}
    counts = Counter(f for fs in observed.values() for f in fs)
    recurring = {f for f, n in counts.items() if n >= 2}
    row = observed.get(target, set())
    if trace is not None:
        trace["singletons"] = sorted(row - recurring)
    best, peers = 0., []
    for name in sorted(profiles):
        if name == target:
            continue
        other = observed[name]
        shared = row & other
        if len(shared) < 2:
            continue
        union = (row | other) & recurring
        score = len(shared) / len(union)
        if trace is not None:
            trace.setdefault("comparisons", []).append(
                {"name": name, "shared": sorted(shared), "union": len(union), "score": score})
        if score >= .5 and score >= best:
            if score > best:
                best, peers = score, []
            peers.append(name)
    if not peers:
        return None
    matched = set().union(*(row & observed[n] for n in peers))
    return {"kind": "similarity", "method": "recurring_jaccard", "subject": "用户", "relation": "整体相似",
            "value": target, "peers": peers, "score": best, "matched": sorted(matched),
            "shared_by_peer": {n: sorted(row & observed[n]) for n in peers},
            "distinct": sorted(row - matched), "evidence": []}


def profile_answer(question, profiles, checks, *, route, trace=None):
    """Read only this object's measurements for a yes/no question. Never impute."""
    target = question.target
    result = {"kind": "unknown", "route": route, "findings": [], "reason": "unknown_title"}
    if target not in profiles and target not in checks:
        return result
    positive, negative = profiles.get(target, set()), checks.get(target, set())
    requested = set(question.features)
    scope = requested or (positive | negative)
    conflicts = scope & positive & negative
    present, absent = (scope & positive) - conflicts, (scope & negative) - conflicts
    missing = scope - positive - negative
    if trace is not None:
        trace.update(present=sorted(present), absent=sorted(absent),
                     unmeasured=sorted(missing), conflicts=sorted(conflicts))
    if requested and conflicts:
        result.update(reason="conflicting_observations", conflicts=sorted(conflicts))
        return result
    if requested and missing and not absent:
        result.update(reason="unmeasured", unmeasured=sorted(missing))
        return result
    details = {"kind": "profile", "subject": "用户", "relation": "直接观察", "value": target,
               "present": sorted(present), "absent": sorted(absent), "conflicts": sorted(conflicts),
               "unmeasured": sorted(missing), "evidence": []}
    result.update(kind="answer", findings=[details], reason="profile")
    if requested:
        result["reason"] = "checked_absent" if absent else "observed"
    else:
        summary = _similarity(target, profiles, checks, trace)
        if summary:
            result["findings"].append(summary)
    return result
