"""Candidate concept trees from replicated, nested feature co-occurrence. No tensor or I/O."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

from .concept_paths import MAX_DEPTH, MAX_WORKS, Path


MAX_FEATURES = 1024


@dataclass(frozen=True)
class Branch:
    path: Path
    core: tuple[str, ...]
    counts: dict[str, int]


def _components(scope, supports, pairs):
    # Each edge joins the works witnessing a repeated, strongly overlapping pair.
    # A lone shared cue cannot bridge two branches. Drop background at every scale.
    neighbors = defaultdict(set)
    for (a, b), common in pairs.items():
        if not common <= scope:
            continue
        sa, sb = supports[a], supports[b]
        if not (sa <= scope and sb <= scope) or len(scope - sa - sb) < 3:
            continue
        if len(common) * len(scope) <= len(sa) * len(sb):
            continue
        first = min(common)
        neighbors[first].update(common)
        for name in common:
            neighbors[name].add(first)
    groups = []
    while neighbors:
        pending = [next(iter(neighbors))]
        group = set()
        while pending:
            name = pending.pop()
            if name not in group:
                group.add(name)
                pending.extend(neighbors.pop(name))
        groups.append(frozenset(group))

    # Only an unassigned work can join a seed, and it cannot become evidence
    # for the next addition. Require two different cues with two witnesses
    # each in exactly one seed. A cue shared between seeds has no vote.
    outside = scope.difference(*groups)
    votes = defaultdict(Counter)
    for names in supports.values():
        if not names <= scope or not names & outside:
            continue
        witnesses = names - outside
        if len(witnesses) < 2:
            continue
        for i, group in enumerate(groups):
            if witnesses <= group:
                for name in names & outside:
                    votes[name][i] += 1
                break
    additions = defaultdict(set)
    for name, counts in votes.items():
        if len(counts) == 1:
            (index, count), = counts.items()
            if count >= 2:
                additions[index].add(name)
    for i, group in enumerate(groups):
        yield group | additions[i]


def hierarchy(profiles: dict[str, set[str]], *, trace=None) -> list[Branch]:
    """Return a forest, without a synthetic all-inclusive parent or forced binary splits."""
    if len(profiles) > MAX_WORKS or any(len(row) > 64 for row in profiles.values()):
        raise ValueError("分层最多支持 128 件作品，每件最多 64 项功能。")
    supports = defaultdict(set)
    for name, features in profiles.items():
        for f in features:
            supports[f].add(name)
    if len(supports) > MAX_FEATURES:
        raise ValueError("分层最多支持 1024 项不同功能。")
    joint = defaultdict(set)
    for name, features in profiles.items():
        for pair in combinations(sorted(features), 2):
            joint[pair].add(name)
    pairs = {pair: names for pair, names in joint.items()
             if len(names) >= 3 and 3 * len(names) >= 2 * max(len(supports[f]) for f in pair)}
    paths = []
    if trace is not None:
        trace.update(support={f: len(s) for f, s in sorted(supports.items())},
                     pairs=[[a, b, len(s)] for (a, b), s in sorted(pairs.items())], splits=[])

    def visit(scope, ancestors):
        candidates = []
        rejected = []
        for group in _components(scope, supports, pairs):
            if group == scope:
                continue
            repeated = {f for f, names in supports.items() if names <= group and len(names) >= 2}
            core = tuple(sorted(f for f in repeated if 3 * len(supports[f]) >= 2 * len(group)))
            # Connectedness alone would join A to C via a large B, even when
            # no anchors support their relationship. Leave those out explicitly.
            anchors = [profiles[n].intersection(core) for n in group]
            complete = [s for s in anchors if len(s) >= 2]
            if (len(core) < 2 or any(len(profiles[n] & repeated) < 2 for n in group)
                    or any(len(a & b) < 2 for a, b in combinations(complete, 2))):
                rejected.append(sorted(group))
                continue
            candidates.append(tuple(sorted(group)))
        # Leave outliers unclassified at the root. Inside a known parent require
        # a complete refinement, so one accidental subset cannot create a sibling.
        covered = sum(map(len, candidates))
        # Count distinct local patterns, including the local part of wider cues.
        # Ten names for the same cut still supply only one pattern.
        patterns = {scope.intersection(names) for names in supports.values()}
        varying = [s for s in patterns if 2 <= len(s) < len(scope)]
        groups = [set(names) for names in candidates]
        local = sum(any(names <= group for group in groups) for names in varying)
        accepted = not ancestors or (len(candidates) >= 2 and covered == len(scope)
                                     and 2 * local > len(varying))
        if trace is not None:
            trace["splits"].append({"members": sorted(scope), "candidates": sorted(candidates),
                                    "insufficient_common_features": sorted(rejected),
                                    "covered": covered, "local": local, "varying": len(varying),
                                    "accepted": bool(candidates) and accepted})
        if not accepted:
            return
        for members in sorted(candidates):
            path = (*ancestors, members)
            paths.append(path)
            if len(path) < MAX_DEPTH and len(members) >= 6:
                visit(frozenset(members), path)

    visit(frozenset(profiles), ())
    # Give a feature to the smallest covering node. Allow a one-report
    # shortfall from half the members, but never relax the two-witness floor.
    branches = []
    for path in reversed(paths):
        group = set(path[-1])
        counts = {f: len(s) for f, s in sorted(supports.items())
                  if s <= group and len(s) >= 2 and 2 * (len(s) + 1) >= len(group)}
        # A large child's private anchors may have high parent frequency.
        # Describe the parent only after giving those features to the child.
        core = tuple(f for f, n in counts.items() if 3 * n >= 2 * len(group))
        branches.append(Branch(path, core, counts))
        for feature in counts:
            del supports[feature]
    return branches[::-1]


def paths_by_feature(branches):
    return {feature: branch.path for branch in branches for feature in branch.counts}
