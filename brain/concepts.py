"""Induce unnamed groups from co-occurrence. No labels, lexical similarity or fixed k."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True)
class Prototype:
    members: tuple[str, ...]
    counts: dict[str, int]


def _feature_groups(profiles, links):
    # Connect supported pairs only when the same work exhibits both pairs
    # with a common endpoint. Merely mentioning X in ABX and CDX is not a link.
    neighbors = {pair: set() for pair in links}
    for features in profiles.values():
        first = {}
        for pair in combinations(sorted(features), 2):
            if pair in neighbors:
                for feature in pair:
                    other = first.setdefault(feature, pair)
                    neighbors[pair].add(other)
                    neighbors[other].add(pair)

    visited = set()
    membership = defaultdict(set)
    for start in neighbors:
        if start in visited:
            continue
        pending = [start]
        while pending:
            pair = pending.pop()
            if pair not in visited:
                visited.add(pair)
                for feature in pair:
                    membership[feature].add(start)
                pending.extend(neighbors[pair])
    # A feature shared by distinct components cannot vote for either of them.
    return {f: next(iter(groups)) for f, groups in membership.items() if len(groups) == 1}


def induce(profiles: dict[str, set[str]], *, trace=None) -> list[Prototype]:
    """Each distinct object votes once, regardless of how often a report was repeated."""
    support = Counter()
    joint = Counter()
    for features in profiles.values():
        support.update(features)
        joint.update(combinations(sorted(features), 2))

    # Require positive association over the marginal frequencies and both conditional
    # frequencies >= 1/2. A feature present on every object cannot connect two groups.
    links = {(a, b): n for (a, b), n in sorted(joint.items())
             if n >= 2 and 2 * n >= max(support[a], support[b]) and n * len(profiles) > support[a] * support[b]}
    components = _feature_groups(profiles, links)
    if trace is not None:
        shared = {f for pair in links for f in pair} - components.keys()
        trace.update(objects=len(profiles), support=dict(sorted(support.items())),
                     links=[[a, b, n] for (a, b), n in links.items()], ambiguous=sorted(shared))

    # Connected features can support a novel combination even if no single object
    # has both. An object spanning components cannot teach either prototype.
    members = defaultdict(list)
    counts = defaultdict(Counter)
    for name, features in profiles.items():
        active = features.intersection(components)
        groups = {components[f] for f in active}
        if len(active) >= 2 and len(groups) == 1:
            group, = groups
            members[group].append(name)
            counts[group].update(active)

    prototypes = []
    for group in sorted(members):
        learned = {f: n for f, n in sorted(counts[group].items()) if n >= 2}
        if len(members[group]) >= 3 and len(learned) >= 2:
            prototypes.append(Prototype(tuple(sorted(members[group])), learned))
    return prototypes


def project(prototypes: list[Prototype], features: set[str], *, trace=None) -> Prototype | None:
    """Separate mean frequency among recognized features from coverage of the query."""
    active = []
    scores = []
    for i, group in enumerate(prototypes):
        hits = sorted(features.intersection(group.counts))
        numerator = sum(group.counts[f] for f in hits)
        denominator = len(group.members) * len(hits)
        if hits:
            active.append((i, hits, numerator, denominator))
        if trace is not None:
            scores.append({"group": i, "matched": hits, "sum_counts": numerator,
                           "coverage": len(hits) / len(features) if features else 0,
                           "denominator": denominator, "score": numerator / denominator if denominator else 0})
    if not features:
        stop = "no_features"
    elif not active:
        stop = "no_supported_group"
    elif len(active) > 1:
        stop = "conflicting_groups"
    else:
        _, hits, numerator, denominator = active[0]
        stop = ("single_feature" if len(hits) < 2 else
                "low_coverage" if 2 * len(hits) <= len(features) else
                "weak_match" if 2 * numerator < denominator else "matched")
    if trace is not None:
        trace.update(features=sorted(features), scores=scores, stop=stop)
    return prototypes[active[0][0]] if stop == "matched" else None
