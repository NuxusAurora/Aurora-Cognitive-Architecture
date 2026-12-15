"""Synthetic worlds for transfer without any feature common to an entire class."""
from collections import Counter, defaultdict
from dataclasses import replace
import random

from .concept_cases import Case
from .concept_transfer import check


def _members(leaves):
    return tuple(sorted(name for leaf in leaves for name in leaf))


def _verify(original, rows, probes):
    def frequencies(data):
        return Counter(f for values in data.values() for f in values)
    check(frequencies(original) == frequencies(rows), "feature frequencies changed")
    check({k: len(r) for k, r in original.items()} == {k: len(r) for k, r in rows.items()}, "lengths changed")
    for q in probes:
        check(q.name not in rows and not any(set(q.features) <= v for v in rows.values()), "probe exposure")
        if not q.path:
            continue
        support = {name for name, values in rows.items() if values.intersection(q.features)}
        peers = set(q.path[-1])
        check(support < peers if q.kind.startswith("gap") else support == peers, "wrong coverage")
        for f in q.features:
            check(2 <= sum(f in row for row in rows.values()) <= len(peers) // 2, "unbalanced cue")


def worlds(seed, layout, parent_pairs):
    """Each branch has the same layout, not necessarily equal sized children.

    Swap only upper-level experiences, or rotate the second cue of each fine
    probe between branches. The questions, title lengths and frequencies stay fixed.
    """
    check(len(layout) >= 2 and len(layout[0]) >= 2 and all(x == layout[0] for x in layout), "layout")
    check(all(n >= 6 and not n % 2 for n in layout[0]), "leaf size")
    rng = random.Random(seed)
    ids = iter(map(str, rng.sample(range(10000000, 99999999), 8000)))
    background = next(ids)
    roots = [[tuple(next(ids) for _ in range(n)) for n in shape] for shape in layout]
    rows = {n: {background, next(ids)} for root in roots for leaf in root for n in leaf}
    probes = []

    def add(leaves, path, count):
        for j in range(count + 1):
            a, b = next(ids), next(ids)
            gap = j == count
            for leaf in leaves:
                order = rng.sample(leaf, len(leaf))
                width = len(leaf) // 2 - int(gap)
                for n in order[:width]:
                    rows[n].add(a)
                for n in order[-width:]:
                    rows[n].add(b)
            kind = ("gap_" if gap else "") + ("fine" if len(path) == 2 else "parent")
            probes.append(Case(kind, next(ids), (a, b), path))

    for root in roots:
        for leaf in root:
            add([leaf], (_members(root), tuple(sorted(leaf))), 6)
    for root in roots:
        add(root, (_members(root),), parent_pairs)
    upper = {f for q in probes if len(q.path) == 1 for f in q.features}
    next_roots = roots[1:] + roots[:1]
    moved = {k: v.copy() for k, v in rows.items()}
    new_groups = {}

    def exposure(name):
        return len(rows[name] & upper)

    for root, other in zip(roots, next_roots):
        new_groups[_members(root)] = _members([*root[:-1], other[-1]])
        for src, dst in zip(sorted(root[-1], key=exposure), sorted(other[-1], key=exposure)):
            moved[dst] = (rows[dst] - upper) | (rows[src] & upper)
    parents = []
    for q in probes:
        if len(q.path) == 1:
            path = (new_groups[q.path[0]],)
        else:
            ancestor, = [group for group in new_groups.values() if set(q.path[-1]) <= set(group)]
            path = (ancestor, q.path[-1])
        parents.append(replace(q, path=path))

    second = [[q.features[1] for q in probes if q.path[0] == _members(root) and len(q.path) == 2]
              for root in roots]
    rename = {src: dst for old, new in zip(second, second[1:] + second[:1]) for src, dst in zip(old, new)}
    crossed = {n: {rename.get(f, f) for f in fs} for n, fs in rows.items()}
    broken = [replace(q, path=()) if len(q.path) == 2 else q for q in probes]
    result = {"original": (rows, probes), "parents": (moved, parents), "cues": (crossed, broken)}
    for profiles, cases in result.values():
        _verify(rows, profiles, cases)
    return result


def controls(rows, probes):
    """Use the same cue marginals in the positive and both conflicting conditions."""
    tests = list(probes)
    leaves = defaultdict(lambda: defaultdict(list))
    for q in probes:
        if len(q.path) == 2:
            leaves[q.path[0]][q.path[1]].append(q)
    roots = list(leaves)
    for root, other in zip(roots, roots[1:] + roots[:1]):
        children = list(leaves[root].values())
        for group, sibling, outside in zip(children, children[1:] + children[:1], leaves[other].values()):
            for q, near, far in zip(group, sibling, outside):
                for kind, swap in (("sibling", near), ("other_root", far)):
                    pair = (q.features[0], swap.features[1])
                    check(not any(set(pair) <= row for row in rows.values()), "exposed conflict")
                    tests.append(Case(kind, q.name, pair))
    seen = set()
    for q in probes:
        a, b = q.features
        tests.extend([Case("single", q.name, (a,)), Case("single", q.name, (b,)),
                      Case("duplicate", q.name, (a, a)), Case("unknown", q.name, ("陌生甲", "陌生乙")),
                      Case("noise", q.name, (a, b, "陌生甲"), q.path),
                      Case("sparse", q.name, (a, b, "陌生甲", "陌生乙"))])
        if len(q.path) == 1:
            child = next(iter(leaves[q.path[0]].values()))[0]
            tests.append(Case("stop_at_parent", q.name, (a, b, child.features[0]), q.path))
        if q.path in seen:
            continue
        seen.add(q.path)
        cues = {f for c in probes if c.path == q.path for f in c.features}
        pair = tuple(sorted(rows[q.path[-1][0]] & cues)[:2])
        check(len(pair) == 2, "no seen pair")
        tests.append(Case("seen", q.name, pair, q.path))
    return tests


def thin(rows, seed, rate):
    """The same random draw at all rates. Keep the original probes even if a cue disappears."""
    rng = random.Random(seed)
    return {n: {f for f in sorted(row) if rng.random() >= rate} for n, row in rows.items()}
