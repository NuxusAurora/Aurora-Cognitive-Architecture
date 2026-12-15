"""No target or question supplied. Count both proposed checks and reference readings."""
import argparse
import json
from pathlib import Path
import random

from brain.curiosity import Observations
from brain.falsification import select
from .active_inquiry import external_cases, synthetic


SUITES = {"dev": range(5201, 5205), "confirm": range(271001, 271025),
          "replication": range(281001, 281025)}
BUDGET = 3


def _observations(rows):
    return Observations(*({n: {f for f, v in row.items() if v is sign} for n, row in rows.items()}
                          for sign in (True, False)))


def _errors(records, truth):
    return {(n, f) for n, row in records.items() for f, v in row.items() if v != truth[n][f]}


def conduct(records, truth, mode):
    """Only the simulator holds truth. A missing measurement costs a read but casts no vote."""
    if mode not in {"accurate", "misled", "independent", "shared"}:
        raise ValueError(mode)
    current = {n: dict(row) for n, row in records.items()}
    attempted = set()
    readings = declined = 0
    for _ in range(BUDGET):
        issue = select(_observations(current), attempted=attempted, seek_exceptions=False)
        if not issue:
            break
        if issue.key in attempted:
            raise AssertionError("asked twice")
        attempted.add(issue.key)
        readings += 1
        actual = truth[issue.target].get(issue.feature)
        if actual is None:
            continue
        first = len(attempted) == 1
        answer = actual ^ (first and mode != "accurate")
        if mode in {"independent", "shared"}:
            readings += 1
            witness = actual ^ (first and mode == "shared")
            if witness != answer:
                declined += 1
                continue
        current[issue.target][issue.feature] = answer
    before = _errors(records, truth)
    after = _errors(current, truth)
    return {"queries": len(attempted), "readings": readings, "disagreements": declined,
            "repaired": len(before - after), "new": len(after - before), "remaining": len(after)}


def _frequency(records, cells):
    data = _observations(records)
    yes = {f: sum(f in row for row in data.yes.values()) for f in data.terms}
    no = {f: sum(f in row for row in data.no.values()) for f in data.terms}

    def priority(cell):
        n, f = cell
        others = yes[f] + no[f] - 1
        against = no[f] if records[n][f] else yes[f]
        return -(against / others if others else .5), n, f
    return sorted(cells, key=priority)


def evaluate(truth, seed):
    cells = sorted((n, f) for n, row in truth.items() for f in row)
    damaged = {n: dict(row) for n, row in truth.items()}
    wrong = set(random.Random(913000 + seed).sample(cells, max(1, len(cells) // 100)))
    for n, f in wrong:
        damaged[n][f] = not damaged[n][f]
    results = {mode: conduct(damaged, truth, mode)
               for mode in ("accurate", "misled", "independent", "shared")}
    clean = conduct(truth, truth, "accurate")
    k = results["accurate"]["queries"]
    if clean["new"] or results["accurate"]["new"] or results["independent"]["new"]:
        raise AssertionError("unexpected collateral change")
    if any(results["shared"][key] != results["misled"][key] for key in ("remaining", "repaired", "new")):
        raise AssertionError("shared source bias unexpectedly vanished")
    return {"cells": len(cells), "errors": len(wrong), "random": k * len(wrong) / len(cells),
            "frequency": len(wrong.intersection(_frequency(damaged, cells)[:k])),
            "clean": clean, **results}


def study(suite, file=None):
    if file is None:
        name = suite
        matrices = [(s, synthetic(s, replication=suite == "replication")[0].training) for s in SUITES[suite]]
    else:
        name, groups = external_cases(file.read_bytes())
        # Each fold's reference block appears exactly once. No class labels.
        matrices = [(i, cases[0].training) for i, cases in sorted(groups.items())]
    trials = [evaluate(matrix, seed) for seed, matrix in matrices]
    report = {"dataset": name, "panels": len(trials)}
    for key, sample in trials[0].items():
        if isinstance(sample, dict):
            report[key] = {k: sum(t[key][k] for t in trials) for k in sample}
        else:
            report[key] = sum(t[key] for t in trials)
    report["above_random"] = sum(t["accurate"]["repaired"] > t["random"] for t in trials)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--suite", choices=tuple(SUITES), default="dev")
    mode.add_argument("--file", type=Path, help="已校验的 zoo.data、flag.data 或 digits.csv.gz")
    opts = parser.parse_args()
    study(opts.suite, opts.file)
