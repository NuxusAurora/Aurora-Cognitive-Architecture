"""Tentative grouping from decoded personal experiences, separate from factual recall."""
from dataclasses import asdict

from .concept_paths import ConceptQuestion, concept_question, path_finding, reports, resolve
from .concepts import induce, project
from .encounters import EVENTS
from .hierarchy import hierarchy, paths_by_feature
from .preferences import PREFERENCES, QUALIFIERS, qualifier_map
from .profiles import profile_answer


__all__ = ["ConceptQuestion", "concept_question", "concept_findings", "reports"]


def recall_profile(model, question, *, trace=None):
    events = model.read(EVENTS)
    if events is None:
        return {"kind": "unknown", "route": "weights", "findings": [], "reason": "unreliable_field"}
    retired = [] if trace is not None else None
    profiles, evidence = reports(events, evidence_for=question.features, superseded=retired)
    checks, negatives = reports(events, absent=True, evidence_for=question.features, superseded=retired)
    answer = profile_answer(question, profiles, checks, route="weights", trace=trace)

    def sources(names):
        return list(dict.fromkeys(text for name in names
                                  for text in [*evidence.get(name, ()), *negatives.get(name, ())]))
    for item in answer["findings"]:
        item["evidence"] = sources([question.target, *item.get("peers", [])])
    if trace is not None and not answer["findings"]:
        trace["excluded"] = sources([question.target])
    if retired:
        trace["superseded"] = [{"feature": f, "value": t} for n, f, t in retired if n == question.target]
    return answer


def _hierarchical(question, profiles, evidence, trace):
    target = question.target
    known = profiles.pop(target, set())
    features = set(question.features) or known
    if trace is not None:
        trace["training"] = {name: sorted(row) for name, row in profiles.items()}
    try:
        branches = hierarchy(profiles, trace=trace)
    except ValueError as error:
        if trace is not None:
            trace.update(stop="profile_limit", reason=str(error))
        return []
    if trace is not None:
        trace["branches"] = [asdict(b) for b in branches]

    def supporting(path):
        return [text for name in path[0] for text in evidence[name]]

    if question.overview:
        return [path_finding("", b.path, b.core, evidence=supporting(b.path), hypothetical=False)
                for b in branches]
    index = paths_by_feature(branches)
    votes = {f: index.get(f, ()) for f in sorted(features)}
    path = resolve(votes, trace=trace)
    if not path:
        return []
    sources = supporting(path)
    if not question.features:
        sources.extend(evidence[target])
    return [path_finding(target, path, features.intersection(index), evidence=sources,
                         hypothetical=bool(question.features))]


def _preferences(values, markers):
    # "玩" describes a preference, never a category. Ambiguous aliases cannot vote.
    tags = qualifier_map(markers)
    items = {}
    for value, positive in values:
        name = value[1:-1] if value.startswith("《") and value.endswith("》") else value
        if name in items or not positive:
            items[name] = None
        else:
            tag = tags.get(value, "")
            items[name] = (value, "" if tag == "玩" else tag)
    return {name: info for name, info in items.items() if info}


def _group_details(group, preferences, evidence):
    anchors = dict(preferences[peer] for peer in group.members if peer in preferences and preferences[peer][1])
    labels = set(anchors.values())
    label = next(iter(labels)) if len(anchors) >= 2 and len(labels) == 1 else ""
    return {"kind": "concept", "subject": "用户", "peers": list(group.members),
            "category": label, "anchors": anchors, "preference": "",
            "evidence": [text for peer in group.members for text in evidence[peer]]}


def concept_findings(model, question, *, trace=None):
    """Fit on the other objects only. Query features and labels never train a link."""
    events = model.read(EVENTS)
    if events is None:
        return []
    profiles, evidence = reports(events)
    if question.hierarchy:
        return _hierarchical(question, profiles, evidence, trace)
    preferences = {}
    if QUALIFIERS in model.keys:
        markers = model.read(QUALIFIERS)
        values = model.read(PREFERENCES)
        if markers is None or values is None:
            return []
        preferences = _preferences(values, markers)

    if question.overview:
        targets = {}
    elif question.category:
        # Hold out the entire unlabeled candidate set, including weak "玩" markers.
        targets = {name: profiles[name] for name, (_, tag) in preferences.items()
                   if not tag and name in profiles}
    else:
        targets = {question.target: set(question.features) or profiles.get(question.target, set())}
    train = {name: features for name, features in profiles.items() if name not in targets}
    # Bound pair construction for a long timeline. Never fit a truncated profile.
    if any(len(features) > 64 for features in train.values()):
        if trace is not None:
            trace["stop"] = "profile_limit"
        return []
    groups = induce(train, trace=trace)
    if trace is not None:
        trace.update(training={name: sorted(features) for name, features in train.items()},
                     groups=[asdict(g) for g in groups], targets={})
    if question.overview:
        return [{**_group_details(g, preferences, evidence), "relation": "作品分组",
                 "value": "、".join(g.members), "matched": [f for f, n in g.counts.items() if n == len(g.members)]}
                for g in groups]
    findings = []
    for name, features in targets.items():
        trial = {} if trace is not None else None
        if trace is not None:
            trace["targets"][name] = trial
        group = project(groups, features, trace=trial)
        if not group:
            continue
        item = _group_details(group, preferences, evidence)
        label = item["category"]
        if trial is not None:
            trial.update(anchors=item["anchors"], label=label)
        if question.category and label != question.category:
            if trial is not None:
                trial["stop"] = "other_category" if label else "no_consensus_label"
            continue
        if not question.features:
            item["evidence"].extend(evidence[name])
        item.update(relation="推测同类", value=name, matched=sorted(features.intersection(group.counts)),
                    preference=preferences[name][0] if question.category else "", hypothetical=bool(question.features))
        findings.append(item)
    return findings
