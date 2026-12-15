"""Shared grammar and conservative decisions over paths, independent of how they were learned."""
from dataclasses import dataclass
import re


TOKEN = r"[\u4e00-\u9fffA-Za-z0-9·-]{1,32}"
FEATURES = rf"{TOKEN}(?:、{TOKEN}){{0,15}}"
_PROBE = re.compile(rf"《({TOKEN})》(?:有({FEATURES})[，,])?"
                    r"(可能属于哪一类|和哪些作品可能是同一类|可能属于哪个大类和小类|可能属于哪一层)")
_LIKES = re.compile(rf"我喜欢的作品里[，,]?哪些可能是({TOKEN})")
_REPORT = re.compile(rf"我(?:测试|完成)了《({TOKEN})》的({FEATURES})")
_ABSENT = re.compile(rf"我测试了《({TOKEN})》确认不支持({FEATURES})")
_OBSERVE = re.compile(rf"我观察到(?:《({TOKEN})》|({TOKEN}?))(没有|有)({FEATURES})")
_REVIEW = re.compile(rf"(?:我复核了|参考复核)《({TOKEN})》确认(没有|有)({TOKEN})")
_REFERENCE = re.compile(rf"参考记录显示《({TOKEN})》(没有|有)({TOKEN})")
_BOTH = re.compile(rf"(?:《({TOKEN})》|({TOKEN}?))既({TOKEN}?)又({TOKEN})")
_AMBIGUOUS = {"它", "它们", "他", "他们", "她", "她们", "这个", "那个", "我", "你"}

MAX_WORKS = 128
MAX_DEPTH = 6
Members = tuple[str, ...]
Path = tuple[Members, ...]


@dataclass(frozen=True)
class ConceptQuestion:
    target: str = ""
    features: tuple[str, ...] = ()
    category: str = ""
    overview: bool = False
    hierarchy: bool = False


def both_attributes(line):
    match = _BOTH.fullmatch(line)
    if match and match[2] not in _AMBIGUOUS:
        a, b = match[3], match[4]
        if a.startswith("会") and b.startswith("会") and min(len(a), len(b)) > 1:
            a, b = a[1:], b[1:]
        return match[1] or match[2], (a, b)


def observation(line):
    """The sign describes the attribute, never the polarity of the episode itself."""
    single = _REVIEW.fullmatch(line) or _REFERENCE.fullmatch(line)
    if single:
        return single[1], (single[3],), single[2] == "有"
    if line.startswith("我观察到"):
        match = _OBSERVE.fullmatch(line)
        if match and match[2] not in _AMBIGUOUS:
            return match[1] or match[2], tuple(match[4].split("、")), match[3] == "有"
        pair = both_attributes(line.removeprefix("我观察到"))
        if pair:
            return pair[0], pair[1], True
    for pattern, present in ((_REPORT, True), (_ABSENT, False)):
        match = pattern.fullmatch(line)
        if match:
            return match[1], tuple(match[2].split("、")), present


def reports(events, *, absent=False, evidence_for=(), superseded=None, reviewed_cells=None):
    """A review closes just one cell. Subsequent ordinary reports can reopen a dispute."""
    records, reviewed = [], {}
    for index, (text, positive) in enumerate(events):
        item = observation(text) if positive else None
        if not item:
            continue
        name, features, present = item
        if _REVIEW.fullmatch(text):
            reviewed[name, features[0]] = index
        if present != absent:
            records.append((index, text, name, features))
    if reviewed_cells is not None:
        reviewed_cells.update(reviewed)
    profiles, evidence = {}, {}
    for index, text, name, features in records:
        current = {f for f in features if reviewed.get((name, f), -1) <= index}
        if superseded is not None:
            for feature in set(features) - current:
                if not evidence_for or feature in evidence_for:
                    superseded.append((name, feature, text))
        if current:
            profiles.setdefault(name, set()).update(current)
        if current and (not evidence_for or current.intersection(evidence_for)):
            evidence.setdefault(name, []).append(text)
    return profiles, evidence


def concept_question(line):
    if line in {"我测试过的作品可以怎么分组", "我测试过的作品可以怎么分层"}:
        return ConceptQuestion(overview=True, hierarchy=line.endswith("分层"))
    match = _PROBE.fullmatch(line)
    if match:
        return ConceptQuestion(match[1], tuple(match[2].split("、")) if match[2] else (),
                               hierarchy=match[3] in {"可能属于哪个大类和小类", "可能属于哪一层"})
    match = _LIKES.fullmatch(line)
    return ConceptQuestion(category=match[1]) if match else None


def resolve(votes: dict[str, Path], *, trace=None) -> Path:
    """One vote per distinct feature. Missing evidence limits depth, contradictory votes veto."""
    path = []
    levels = []
    matched = sum(bool(p) for p in votes.values())
    if not votes:
        stop = "no_features"
    elif not matched:
        stop = "no_supported_group"
    elif matched < 2:
        stop = "single_feature"
    elif 2 * matched <= len(votes):
        stop = "low_coverage"
    else:
        stop = "matched"
        for depth in range(max(map(len, votes.values()))):
            layer = {f: p[depth] for f, p in votes.items() if len(p) > depth}
            choices = set(layer.values())
            levels.append({"level": depth + 1, "features": sorted(layer), "alternatives": len(choices)})
            if len(choices) != 1:
                path.clear()
                stop = "conflicting_groups"
                break
            if len(layer) < 2:
                stop = "insufficient_detail"
                break
            path.append(next(iter(choices)))
    if trace is not None:
        trace.update(votes={f: [list(group) for group in p] for f, p in votes.items()},
                     levels=levels, matched=matched, total=len(votes), stop=stop)
    return tuple(path)


def path_finding(target, path, features, *, evidence=(), hypothetical=True):
    return {"kind": "concept", "subject": "用户", "relation": "推测层级" if target else "作品分层",
            "value": target or "、".join(path[-1]), "category": "", "peers": list(path[-1]),
            "path": [list(group) for group in path], "matched": sorted(features),
            "anchors": {}, "preference": "", "hypothetical": hypothetical, "evidence": list(evidence)}
