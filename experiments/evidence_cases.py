"""Anonymous crossing sets. Test keys and group assignments stay in the evaluator."""
from collections import Counter
from dataclasses import dataclass, replace
import random

from .concept_transfer import check


@dataclass(frozen=True)
class Probe:
    kind: str
    name: str
    cues: tuple[str, ...]
    state: str
    groups: tuple[tuple[str, ...], ...] = ()

    def text(self):
        return f"《{self.name}》有{'、'.join(self.cues)}，可能属于哪几类？"


def _frequency(rows):
    return Counter(f for row in rows.values() for f in row)


def _validate(rows, negatives, probes):
    check(not any(rows[n] & fs for n, fs in negatives.items()), "contradictory observation")
    for q in probes:
        check(q.name not in rows, "training title")
        if q.kind in ("single", "multi", "conflict", "insufficient", "partial", "triple"):
            check(all(len(row.intersection(q.cues)) <= 1 for row in rows.values()), "direct cooccurrence")
        if q.kind == "conflict":
            check(not any(row.intersection(q.cues) and negatives.get(n, set()).intersection(q.cues)
                          for n, row in rows.items()), "direct counterevidence")
        if len(q.groups) > 1:
            check(set.intersection(*map(set, q.groups)), "missing overlap")
            for a in q.groups:
                check(all(not set(a) <= set(b) for b in q.groups if a != b), "nested answer")
        if q.groups and q.kind != "seen":
            check(any(not rows[n].intersection(q.cues) for g in q.groups for n in g), "no missing peers")


def panel(seed, private=8, bridges=2, *, pairs=3, context=6, triple=False):
    """Six overlapping categories, opposite categories checked in both directions.

    Each probe uses cues unique to private works. The shared works must be
    recovered from other, incomplete experiences. For two corresponding cues,
    only works *without* the local cue are checked for the other one.
    """
    check(private >= 8 and not private % 2 and 1 <= bridges <= 4, "invalid sizes")
    rng = random.Random(seed)
    ids = iter(map(str, rng.sample(range(10000000, 99999999), 3000)))
    base = [tuple(next(ids) for _ in range(private)) for _ in range(6)]
    connectors = [tuple(next(ids) for _ in range(bridges)) for _ in base]
    common = next(ids)
    rows = {n: {common, next(ids)} for section in base + connectors for n in section}
    groups, tests = [], []
    for i, own in enumerate(base):
        group = tuple(sorted(own + connectors[i - 1] + connectors[i]
                             + (connectors[i - 2] if triple else ())))
        groups.append(group)
        tests.append([])
        for j in range(pairs + context):
            a, b = next(ids), next(ids)
            subset = own if j < pairs else group
            if j < pairs:
                tests[-1].append((a, b))
            left = set(rng.sample(subset, len(subset) // 2))
            for name in subset:
                rows[name].add(a if name in left else b)

    opposite = (3, 4, 5, 0, 1, 2)
    alternate = (2, 4, 0, 5, 1, 3)

    def checks_for(mates, *, unilateral=False):
        result = {}
        for i, j in enumerate(mates):
            if unilateral and i > j:
                continue
            for n in base[i]:
                same_side = j != opposite[i]
                result[n] = {x if (a in rows[n]) == same_side else y
                             for (a, _), (x, y) in zip(tests[i], tests[j])}
        return result

    both = checks_for(opposite)
    probes = []
    for i, group in enumerate(groups):
        j = (i + 1) % 6
        near = (i + 2) % 6
        if not triple:
            check(set(groups[i]).isdisjoint(groups[near]), "unexpected intersection")
        check(set(groups[i]).isdisjoint(groups[opposite[i]]), "opposite groups overlap")
        sample = tuple(sorted(rows[base[i][0]] & {f for pair in tests[i] for f in pair}))[:2]
        probes.append(Probe("seen", next(ids), sample, "supported", (group,)))
        for k, (a, b) in enumerate(tests[i]):
            x, y = tests[j][k]
            c, d = tests[opposite[i]][k]
            name = next(ids)
            probes.extend([
                Probe("single", name, (a, b), "supported", (group,)),
                Probe("multi", name, (a, b, x, y), "supported", tuple(sorted((group, groups[j])))),
                Probe("partial", name, (a, y), "supported"),
                Probe("conflict", name, (a, c) if i < 3 else (b, d), "exclusive"),
                Probe("direct", name, (a, d), "exclusive"),
                Probe("mixed", name, (a, b, x, y, c), "exclusive"),
                Probe("one_cue", name, (a,), "insufficient"),
                Probe("duplicate", name, (a, a), "insufficient"),
                Probe("unfamiliar", name, (a, next(ids)), "insufficient"),
            ])
            if triple:
                probes.append(Probe("triple", name, (a, b, x, y, *tests[near][k]), "supported",
                                    tuple(sorted((group, groups[j], groups[near])))))
            else:
                probes.append(Probe("insufficient", name, (a, tests[near][k][1]), "insufficient"))

    _validate(rows, both, probes)
    def margins(kind):
        return Counter(f for q in probes if q.kind == kind for f in q.cues)

    for kind in ("partial", "conflict", "direct") + (() if triple else ("insufficient",)):
        check(margins(kind) == margins("single"), "probe frequency mismatch")
    missing = [replace(q, state="insufficient") if q.state == "exclusive" else q for q in probes]
    variants = {"both": (rows, both, probes), "untested": (rows, {}, missing),
                "one_way": (rows, checks_for(opposite, unilateral=True), missing)}
    # Keep all the positive evidence of a shared context. Directly test the
    # two alternatives within that context, leaving the query exactly as it was.
    within, unilateral = {}, {}
    conflicts = [replace(q, state="exclusive", groups=()) for q in probes if q.kind == "single"]
    for q in conflicts:
        a, b = q.cues
        for n, row in rows.items():
            if a in row:
                unilateral.setdefault(n, set()).add(b)
                within.setdefault(n, set()).add(b)
            if b in row:
                within.setdefault(n, set()).add(a)
    variants["within"] = (rows, within, conflicts)
    variants["disagreement"] = (rows, unilateral, [replace(q, state="insufficient") for q in conflicts])
    if not triple:
        # Both pairings preserve the number of checks at every work and for
        # every feature. Use only questions whose expected state flips.
        new = checks_for(alternate)
        check(_frequency(both) == _frequency(new) and
              {n: len(v) for n, v in new.items()} == {n: len(v) for n, v in both.items()}, "check counts")
        partner = {f: i for i, ts in enumerate(tests) for pair in ts for f in pair}
        changes = []
        for q in probes:
            if q.kind in {"conflict", "insufficient"}:
                a, b = map(partner.get, q.cues)
                state = "exclusive" if alternate[a] == b else "insufficient"
                if state != q.state:
                    changes.append(replace(q, state=state))
        variants["swap"] = (rows, new, changes)
    # Keep every cue margin and every row length. The same dual-category
    # questions must now return new shared works in both sets.
    mapping = {a: b for source, target in zip(connectors, connectors[1:] + connectors[:1])
               for a, b in zip(source, target)}
    moved = {mapping.get(n, n): row.copy() for n, row in rows.items()}
    changed = [replace(q, groups=tuple(sorted(tuple(sorted(mapping.get(n, n) for n in group))
                                             for group in q.groups))) for q in probes if q.groups]
    check(_frequency(rows) == _frequency(moved) and all(len(moved[n]) == len(v) for n, v in rows.items()),
          "changed row lengths")
    _validate(moved, both, changed)
    variants["move"] = (moved, both, changed)
    return variants
