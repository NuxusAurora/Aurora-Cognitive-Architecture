"""Construct gold paths independently of the induction algorithm and the neural reader."""
from dataclasses import dataclass, replace
import random

from .concept_transfer import check, materials, probe


REGRESSION = ((33, 3), (1212, 5), (82391, 4))
DEVELOPMENT = ((1207, ((4, 6, 8), 6)), (7128, (((4, 6), 8), (6, 4))))
CONFIRMATION = ((90173, ((4, 6), 8)), (46027, ((6, 4, 8), (4, 8))),
                (81263, (((4, 6), 8), (4, 6))))
NOVEL = {"parent", "fine"}


@dataclass(frozen=True)
class Case:
    kind: str
    name: str
    features: tuple
    path: tuple = ()

    def text(self, hierarchical=False):
        text = probe(self.name, *self.features)
        return text.replace("可能属于哪一类", "可能属于哪个大类和小类") if hierarchical else text

    def moved(self, mapping):
        return replace(self, path=tuple(tuple(sorted(mapping[n] for n in group)) for group in self.path))


def regression(seed, size):
    rows, groups, cases = materials(random.Random(seed), size)
    parent = tuple(sorted(groups[0] + groups[1]))
    for name in parent:
        rows[name].update(("X", "Y"))
    paths = [((parent,) if i < 2 else ()) + (tuple(g),) for i, g in enumerate(groups)]
    tests = [Case("fine", name, (a, b), paths[i]) for i, name, a, b, _ in cases]
    tests.extend(Case("cross", name, (a, other)) for _, name, a, _, other in cases)
    tests.append(Case("seen_parent", "新作", ("X", "Y"), (parent,)))
    # Same mapping as stage five, including the fine-level participants.
    rotation = {a: b for old, new in zip(groups, groups[1:] + groups[:1]) for a, b in zip(old, new)}
    return rows, tests, rotation


def nested(seed, layout):
    """Leaves have even, unequal sizes. Each novel pair is split within every descendant leaf."""
    rng = random.Random(seed)
    ids = iter(str(i) for i in rng.sample(range(10000000, 99999999), 4000))
    background = next(ids)
    rows, probes = {}, []

    def build(shape):
        if isinstance(shape, int):
            group = [next(ids) for _ in range(shape)]
            for name in group:
                rows[name] = {background, next(ids)}
            return [group], []
        children = [build(child) for child in shape]
        return [g for leaves, _ in children for g in leaves], children

    def populate(node, ancestors):
        leaves, children = node
        members = tuple(sorted(n for leaf in leaves for n in leaf))
        path = (*ancestors, members)
        core = (next(ids), next(ids))
        for name in members:
            rows[name].update(core)
        probes.append(Case("seen", next(ids), core, path))
        for _ in range(1 if children else 3):
            a, b = next(ids), next(ids)
            for leaf in leaves:
                left = rng.sample(leaf, len(leaf) // 2)
                for name in leaf:
                    rows[name].add(a if name in left else b)
            probes.append(Case("parent" if children else "fine", next(ids), (a, b), path))
        for child in children:
            populate(child, path)

    for root in layout:
        populate(build(root), ())
    return rows, probes


def controlled(rows, probes):
    """No training call receives these cases or the tree used to generate them."""
    tests = list(probes)
    leaves = [q for q in probes if q.kind == "fine"]
    for q in probes:
        if q.kind not in NOVEL:
            continue
        name, (a, b) = q.name, q.features
        check(name not in rows and not any({a, b} <= row for row in rows.values()), "leaked test")
        check(all(sum(f in rows[n] for n in q.path[-1]) * 2 == len(q.path[-1]) for f in (a, b)),
              "unbalanced within node")
        tests.extend((Case("single", name, (a,)), Case("single", name, (b,)),
                      Case("unfamiliar", name, ("未见甲", "未见乙")),
                      Case("noise", name, (a, b, "未见甲"), q.path),
                      Case("sparse", name, (a, b, "未见甲", "未见乙")),
                      Case("repeated", name, (a, a))))
        other = next(r for r in leaves if r.path[0] != q.path[0])
        tests.append(Case("other_root", name, (a, other.features[0])))
        if q.kind == "fine":
            sibling = next((r for r in leaves if r.path[0] == q.path[0] and r.path != q.path), None)
            if sibling:
                tests.append(Case("sibling", name, (a, sibling.features[0])))
        else:
            child = next(r for r in leaves if r.path[:len(q.path)] == q.path)
            tests.append(Case("stop_at_parent", name, (a, b, child.features[0]), q.path))
    return tests
