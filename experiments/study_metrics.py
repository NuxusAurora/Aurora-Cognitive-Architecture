"""Frozen study material and scoring. Expected answers are independent of ACA's memory code."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures" / "continual-v1"
PLASTICITY_SUITES = ("bridge", "native-c", "native-d", "native-e", "native-f",
                    "native-g", "native-h", "native-i", "native-j", "native-k", "native-l",
                    "native-m", "native-n", "native-o", "native-p")


def fixture(split, section):
    name = f"{split}-{section}.json"
    directory = FIXTURES if split in {"dev", "confirm"} else FIXTURES.parent / "continual-v2"
    if split in PLASTICITY_SUITES:
        directory = FIXTURES.parent / "plasticity"
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    raw = (directory / name).read_text(encoding="utf-8")
    digest = hashlib.sha256(raw.encode()).hexdigest()
    if digest != manifest[name]:
        raise ValueError(f"Frozen study fixture changed: {name}")
    return json.loads(raw), digest


@dataclass(frozen=True)
class Probe:
    subject: str
    relation: str
    text: str
    timeline: tuple
    unknown_type: str | None = None

    def expected(self, round_no):
        return next((labels for at, labels in reversed(self.timeline) if at <= round_no), frozenset())


def load_probes(material):
    probes = []
    for subject, relation, changes in material["cases"]:
        timeline = tuple((at, frozenset((s.removeprefix("!"), not s.startswith("!")) for s in values))
                         for at, values in changes)
        if not timeline or any(not labels for _, labels in timeline):
            raise ValueError("Expected answers must be present for a known slot")
        if [at for at, _ in timeline] != sorted({at for at, _ in timeline}):
            raise ValueError("Expected-answer revisions must advance in time")
        for template in material["templates"][relation]:
            probes.append(Probe(subject, relation, template.format(s=subject), timeline))
    for subject, relation, kind in material["unknown"]:
        for template in material["templates"][relation]:
            probes.append(Probe(subject, relation, template.format(s=subject), (), kind))
    if len({p.text for p in probes}) != len(probes):
        raise ValueError("Duplicate blind question")
    return probes


def record(counts, key, success):
    counts[key][0] += int(success)
    counts[key][1] += 1


def score_round(probes, predictions, round_no, prior_hits=None, *, diagnostics=False):
    if len(predictions) != len(probes) or (prior_hits is not None and len(prior_hits) != len(probes)):
        raise ValueError("One prediction and prior outcome are required per probe")
    expected = [p.expected(round_no) for p in probes]
    owners = defaultdict(set)
    for p, labels in zip(probes, expected):
        for label in labels:
            owners[p.relation, label].add(p.subject)

    totals = defaultdict(lambda: [0, 0])
    by_relation = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    hits, errors = [], []
    for i, (p, output, gold) in enumerate(zip(probes, predictions, expected)):
        predicted = frozenset((value, polarity) for value, polarity in output)
        prior = p.expected(round_no - 1)
        exact = predicted == gold
        hits.append(exact)
        categories = []
        if gold:
            kind = "new" if not prior else "old" if prior == gold else "revised"
            categories.extend([("known", exact), (kind, exact)])
            wrong = predicted - gold
            intruded = any(owners[p.relation, label] - {p.subject} for label in wrong)
            categories.append(("other_person_intrusion", intruded))
            if kind == "old" and prior_hits is not None and prior_hits[i]:
                categories.append(("lost_previously_correct", not exact))
            if kind == "revised":
                categories.append(("retired_answer", bool(predicted & (prior - gold))))
        elif p.unknown_type:
            categories.extend([("permanent_unknown", exact), (p.unknown_type, exact)])
        else:
            categories.append(("future_unknown", exact))
        for category, success in categories:
            record(totals, category, success)
            record(by_relation[p.relation], category, success)
        if diagnostics and not exact:
            errors.append({"question": p.text, "relation": p.relation, "expected": sorted(gold),
                           "predicted": sorted(predicted)})
    result = {"total": dict(totals), "by_relation": {k: dict(v) for k, v in by_relation.items()}}
    if diagnostics:
        result["errors"] = errors
    return result, hits


def pooled(rounds):
    total = defaultdict(lambda: [0, 0])
    relations = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for row in rounds:
        for metric, pair in row["score"]["total"].items():
            total[metric] = [a + b for a, b in zip(total[metric], pair)]
        for relation, metrics in row["score"]["by_relation"].items():
            for metric, pair in metrics.items():
                bucket = relations[relation][metric]
                bucket[0] += pair[0]
                bucket[1] += pair[1]
    return {"total": dict(total), "by_relation": {k: dict(v) for k, v in relations.items()},
            "publications": dict(Counter(row["status"] for row in rounds))}
