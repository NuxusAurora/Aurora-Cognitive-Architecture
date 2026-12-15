"""Offline test on UCI Flags. No field names or category constraints reach training."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import tempfile

import torch

from .concept_transfer import check
from .evidence_external import external_probes
from .evidence_learning import read
from .experience_learning import fit


# UCI Flags (1990), donated by R. S. Forsyth, CC BY 4.0. https://doi.org/10.24432/C52C7Z
_DIGEST = "ff7061c0838b2916906040057a2fb6505b5ed43c7f4a231a2c59d0e37bdac3fb"
_BINARY = (*range(10, 17), *range(23, 28))
_SINGLE = (17, 28, 29)


def flags(records):
    """Use only colours, marks, main hue and two corners. Block identical profiles."""
    rows, codes, blocks = {}, {}, defaultdict(list)
    ids = iter(map(str, random.Random(13051).sample(range(10000000, 99999999), 1000)))
    for line in records:
        check(len(line) == 30 and all(line[j] in ("0", "1") for j in _BINARY), "unexpected flag record")
        name = next(ids)
        features = set()
        for j in (*_BINARY, *_SINGLE):
            if j in _BINARY and line[j] == "0":
                continue
            key = (j, line[j])
            if key not in codes:
                codes[key] = next(ids)
            features.add(codes[key])
        rows[name] = features
        blocks[tuple(sorted(features))].append(name)
    fields = [{code for (k, _), code in codes.items() if k == j} for j in _SINGLE]
    order = list(blocks.values())
    random.Random(14051).shuffle(order)
    folds, sizes = {}, [0, 0]
    for block in sorted(order, key=len, reverse=True):
        i = int(sizes[0] > sizes[1])
        folds.update({name: i for name in block})
        sizes[i] += len(block)
    return rows, fields, folds


def probes_for(train, held, fields):
    return external_probes(train, held, fields, "field")


def assess(root, train, probes, checks, index, corroborate):
    report, snapshot = fit(root, 9111 + index, train, checks=checks, corroborate=corroborate)
    report.update(fold=index, scheduled=Counter(q.kind for q in probes))
    if snapshot is None:
        return report
    _, answers = read(snapshot, probes)
    counts, first = defaultdict(Counter), {}
    for q, answer in zip(probes, answers):
        row = counts[q.kind]
        row["total"] += 1
        state = answer["evidence_state"]
        row[state] += 1
        row["assigned"] += bool(answer["findings"])
        if state != "insufficient" and state != q.state:
            first.setdefault(q.kind, {"question": q.text(), "expected": q.state,
                                     "observed": state, "basis": answer.get("basis")})
    return {**report, "cold": len(answers), "results": counts, "first_reversals": first}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="UCI Flags 原版 flag.data")
    args = parser.parse_args()
    raw = args.file.read_bytes()
    if sha256(raw).hexdigest() != _DIGEST:
        parser.error("flag.data 与冻结的数据摘要不符。")
    torch.set_num_threads(1)
    rows, fields, folds = flags([line.split(",") for line in raw.decode("ascii").splitlines()])
    totals = {}
    for index in (0, 1):
        train = {n: r for n, r in rows.items() if folds[n] != index}
        held = {n: r for n, r in rows.items() if folds[n] == index}
        vocabulary = set().union(*train.values())
        probes = probes_for(train, held, fields)
        positives = set()
        for name, members in (("positive", set()), ("single", set().union(*fields)), ("all", vocabulary)):
            measured = members & vocabulary
            checks = {n: measured - r for n, r in train.items() if measured - r}
            negatives = set()
            for corroborate in (False, True):
                with tempfile.TemporaryDirectory() as tmp:
                    report = assess(Path(tmp), train, probes, checks, index, corroborate)
                positives.add(report["observations_sha256"])
                negatives.add(report["checks_sha256"])
                check(len(positives) == len(negatives) == 1, "mismatched observations")
                arm = name + ("_checked" if corroborate else "_initial")
                out = totals.setdefault(arm, {"status": Counter(), "cold": 0, "scheduled": Counter(),
                                              "results": defaultdict(Counter)})
                out["status"][report["status"]] += 1
                out["scheduled"].update(report["scheduled"])
                out["cold"] += report.get("cold", 0)
                for kind, row in report.get("results", {}).items():
                    out["results"][kind].update(row)
                print(json.dumps({"arm": arm, **report}, allow_nan=False), flush=True)
    print(json.dumps({"summary": totals}, allow_nan=False))
    if any(item["status"]["published"] != 2 for item in totals.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
