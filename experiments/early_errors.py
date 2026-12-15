"""Audit one of three sparse answers, without telling the auditor the order or the error."""
import argparse
import json
from pathlib import Path
import random
from statistics import fmean

from brain.falsification import select
from .active_falsification import _brier, _panel
from .active_inquiry import ANCHOR, BUDGET, TARGET, _run, external_cases, synthetic


SUITES = {"dev": range(5101, 5105), "confirm": range(231001, 231025),
          "replication": range(241001, 241025), "bridge": range(251001, 251025),
          "bridge-sparse": range(261001, 261025)}
CONDITIONS = ("first", "last", "random", "clean")


def _history(case, condition):
    """The simulator alone knows which response, if any, to flip."""
    position = {"first": 0, "last": BUDGET - 1,
                "random": random.Random(701000 + case.seed).randrange(BUDGET), "clean": -1}[condition]

    def feedback(f, step):
        return case.available[f] ^ (step == position)

    order, _ = _run(case.training, set(case.available), feedback, "active", BUDGET,
                    random.Random(case.seed), screen=True)
    return order, {f: feedback(f, step) for step, f in enumerate(order)}


def _pick(training, allowed, recorded, *, impact, anchor=False):
    # Expose the same visible training columns as stage ten. Do not reveal the
    # order of answers. Missing but testable properties can compete for budget.
    if anchor:
        training = {n: {**row, ANCHOR: True} for n, row in training.items()}
        recorded = {**recorded, ANCHOR: True}
    data = _panel(training, dict(sorted(recorded.items())))
    blocked = {("profile", TARGET, f) for f in data.terms - allowed}
    issue = select(data, focus=TARGET, attempted=blocked, impact=impact, seek_exceptions=False)
    if issue and (issue.feature not in allowed or issue.target != TARGET):
        raise AssertionError("unavailable measurement selected")
    return issue


def evaluate(case, condition, *, anchor=False):
    if len(case.sealed) != 3 or case.available.keys() & case.sealed.keys():
        raise ValueError("overlap between eligible and held-out columns")
    order, recorded = _history(case, condition)
    errors = {f for f in recorded if recorded[f] != case.available[f]}
    before = _brier(case, recorded)
    result = {"asked": len(order), "errors": len(errors), "before_brier": before}
    for enabled, key in ((False, "original"), (True, "active")):
        issue = _pick(case.training, set(case.available), recorded, impact=enabled, anchor=anchor)
        after = dict(recorded)
        if issue:
            after[issue.feature] = case.available[issue.feature]
        result[key] = {"queries": int(bool(issue)), "impact": int(bool(issue and issue.basis.get("impact"))),
                       "repaired": int(bool(issue and issue.feature in errors)),
                       "new_measurement": int(bool(issue and issue.feature not in recorded)),
                       "brier": _brier(case, after)}
        if anchor:
            plain = _pick(case.training, set(case.available), recorded, impact=enabled)
            result[key]["anchor_changed_choice"] = int((plain and plain.key) != (issue and issue.key))
    # Give comparison arms access to order, but never to errors when selecting.
    # Spending a query on a new consequence also costs one matched recheck.
    choices = order if result["active"]["queries"] else []
    result["first"] = int(bool(choices) and choices[0] in errors)
    result["last"] = int(bool(choices) and choices[-1] in errors)
    result["random"] = len(errors) / len(choices) if choices else 0.
    result["random_brier"] = (fmean(_brier(case, {**recorded, f: case.available[f]}) for f in choices)
                              if choices else before)
    return result


def summary(results):
    def aggregate(rows, key):
        return (fmean if key.endswith("brier") else sum)(r[key] for r in rows)

    report = {"targets": len(results)}
    for key, value in results[0].items():
        if isinstance(value, dict):
            report[key] = {k: aggregate([r[key] for r in results], k) for k in value}
        else:
            report[key] = aggregate(results, key)
    return report


def study(suite, file=None):
    if file:
        name, groups = external_cases(file.read_bytes())
    else:
        name = suite
        groups = {s: synthetic(s, replication=suite in {"replication", "bridge-sparse"}) for s in SUITES[suite]}
    for condition in CONDITIONS:
        results, better, worse = [], 0, 0
        for _, cases in sorted(groups.items()):
            batch = [evaluate(case, condition, anchor=suite.startswith("bridge")) for case in cases]
            results.extend(batch)
            delta = sum(r["active"]["repaired"] - r["random"] for r in batch)
            better += int(delta > 1e-10)
            worse += int(delta < -1e-10)
        print(json.dumps({"dataset": name, "condition": condition, "groups": len(groups),
                          "groups_better": better, "groups_worse": worse, "summary": summary(results)},
                         allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--suite", choices=tuple(SUITES), default="dev")
    mode.add_argument("--file", type=Path, help="已校验的 zoo.data、flag.data 或 digits.csv.gz")
    args = parser.parse_args()
    study(args.suite, args.file)
