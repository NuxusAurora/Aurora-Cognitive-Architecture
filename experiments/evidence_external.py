"""Independent evidence and membership checks on the original UCI Zoo records."""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import tempfile

import torch

from .concept_transfer import check
from .evidence_audit import groups
from .evidence_cases import Probe
from .evidence_learning import read
from .experience_external import _DIGEST, split
from .experience_learning import fit


def material(records, *, multiple=False):
    """Remove both additional labels BEFORE duplicate blocking and anonymization."""
    masked = [row.copy() for row in records]
    if multiple:
        for row in masked:
            row[5] = row[6] = "0"  # airborne, aquatic
    rows, types, folds, legs = split(masked)
    labels = {n: {types[n]} for n in rows}
    if multiple:
        for n, row in zip(rows, records):
            if row[5] == "1":
                labels[n].add("airborne")
            if row[6] == "1":
                labels[n].add("aquatic")
    return rows, labels, folds, legs


def external_probes(train, held, fields, suffix):
    """Keep held-out positives separate from impossible values of a single field."""
    check(not any(r in train.values() for r in held.values()), "profile leakage")
    frequencies = Counter(f for row in train.values() for f in row)
    # Every held profile is possible, including the rare and unfamiliar ones.
    probes = [Probe("profile", n, tuple(sorted(row)), "supported") for n, row in held.items()]
    positive_pairs = sorted({pair for row in held.values() for pair in combinations(sorted(row), 2)})
    for pair in positive_pairs:
        seen = any(set(pair) <= row for row in train.values())
        kind = "seen" if seen else "novel"
        if any(frequencies[f] < 2 for f in pair):
            kind = "rare"
        probes.append(Probe(kind, "新作", pair, "supported"))
    for field in fields:
        familiar = sorted(f for f in field if frequencies[f] >= 2)
        for pair in combinations(familiar, 2):
            kind = "frequent" if min(frequencies[f] for f in pair) >= 4 else "rare"
            probes.append(Probe(kind + "_" + suffix, "新作", pair, "exclusive"))
    return probes


def study(root, index, panel, condition, *, corroborate=False):
    rows, labels, folds, legs = panel
    train = {n: r for n, r in rows.items() if folds[n] != index}
    held = {n: r for n, r in rows.items() if folds[n] == index}
    vocabulary = set().union(*train.values())
    # Only training columns are visible. Type and any withheld attributes
    # never enter the positive matrix, the negative observations or the split.
    measured = {"positive": set(), "legs": vocabulary & legs, "all": vocabulary,
                "multiple": vocabulary & legs}[condition]
    checks = {n: measured - row for n, row in train.items() if measured - row}
    probes = external_probes(train, held, [legs], "legs")

    report, snapshot = fit(root, 9700 + index, train, checks=checks, corroborate=corroborate)
    report.update(fold=index, condition=condition, scheduled=Counter(q.kind for q in probes))
    if snapshot is None:
        return report
    _, answers = read(snapshot, probes)
    counts, stops = defaultdict(Counter), Counter()
    for q, answer in zip(probes, answers):
        row = counts[q.kind]
        row["total"] += 1
        row[answer["evidence_state"]] += 1
        row["assigned"] += bool(groups(answer))
        if q.kind != "profile":
            continue
        stops[answer["reason"]] += 1
        expected = tuple(sorted(set(tuple(sorted(n for n in train if label in labels[n]))
                                    for label in labels[q.name])))
        row["exact"] += groups(answer) == expected
        row["wrong"] += bool(groups(answer)) and groups(answer) != expected
        if len(expected) > 1:
            row["multiple"] += 1
            row["multiple_exact"] += groups(answer) == expected
    report.update(cold=len(answers), results=counts, stops=stops)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="UCI Zoo 原版 zoo.data")
    parser.add_argument("--corroborate", action="store_true")
    args = parser.parse_args()
    raw = args.file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _DIGEST:
        parser.error("zoo.data 与冻结的数据摘要不符。")
    torch.set_num_threads(1)
    records = [line.split(",") for line in raw.decode("ascii").splitlines()]
    totals, baseline = {}, {}
    for condition in ("positive", "legs", "all", "multiple"):
        panel = material(records, multiple=condition == "multiple")
        out = totals[condition] = {"status": Counter(), "cold": 0, "scheduled": Counter(),
                                   "results": defaultdict(Counter), "stops": Counter()}
        for index in range(5):
            with tempfile.TemporaryDirectory() as tmp:
                report = study(Path(tmp), index, panel, condition, corroborate=args.corroborate)
            digest = report["observations_sha256"]
            if condition != "multiple":
                check(baseline.setdefault(index, digest) == digest, "positive observations changed")
            out["status"][report["status"]] += 1
            out["scheduled"].update(report["scheduled"])
            out["cold"] += report.get("cold", 0)
            out["stops"].update(report.get("stops", {}))
            for kind, row in report.get("results", {}).items():
                out["results"][kind].update(row)
            print(json.dumps(report, allow_nan=False), flush=True)
    print(json.dumps({"summary": totals, "corroborate": args.corroborate}, allow_nan=False))
    if any(item["status"]["unpublished"] for item in totals.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
