"""Repeatable, budget-matched audits of already recorded signs. Never publishes weights."""
import argparse
from collections import Counter
from itertools import permutations
import json
from pathlib import Path
import random
from statistics import fmean

from brain.curiosity import Observations
from brain.falsification import assess, select
from .active_inquiry import BUDGET as ACQUISITION, TARGET, _run, _visible, external_cases, synthetic


SUITES = {"dev": range(5101, 5105), "confirm": range(211001, 211025),
          "replication": range(221001, 221025)}
BUDGET = 2


def _panel(training, known):
    # The synthetic constant anchor used by the old predictor is not a cue for the audit.
    rows = {**training, TARGET: known}
    return Observations(*({n: {f for f, v in row.items() if v is sign} for n, row in rows.items()}
                          for sign in (True, False)))


def _select(training, known, allowed, *, current=False):
    """The controller only sees the visible state and the eligible question names."""
    data = _panel(training, known)
    blocked = {("profile", TARGET, f) for f in data.terms - allowed}
    ranked = []
    issue = select(data, focus=TARGET, attempted=blocked, ranking=ranked, impact=current, seek_exceptions=current)
    if any(p.feature not in allowed or p.target != TARGET for p in ranked):
        raise AssertionError("question outside audit scope")
    return issue, ranked


def _brier(case, known):
    data = _visible(case.training)
    for feature, value in known.items():
        (data.yes if value else data.no)[TARGET].add(feature)
    prediction = data.compare(TARGET).predict()
    return fmean((prediction.get(k, .5) - v) ** 2 for k, v in case.sealed.items())


def _initial(case, mode):
    if len(case.sealed) != 3 or case.available.keys() & case.sealed.keys():
        raise ValueError("禁问的三项不能在可查范围内。")
    observed = dict(case.available)
    if mode == "clean":
        return observed
    if mode in {"three", "extended"}:
        # Use the actual stage-ten policy. The environment alone knows which answer was reversed.
        def mislead(feature, step):
            return case.available[feature] ^ (step == 0)
        visited, _ = _run(case.training, set(case.available), mislead, "active", ACQUISITION,
                          random.Random(case.seed), screen=True)
        if mode == "three":
            observed = {f: observed[f] for f in visited}
        if not visited:
            return observed
        wrong = visited[0]
    elif mode in {"corrupt", "bad_review", "shuffle"}:
        wrong = random.Random(601000 + case.seed).choice(sorted(observed))
    else:
        raise ValueError(mode)
    observed[wrong] = not observed[wrong]
    return observed


def _audit(training, recorded, measure, *, use_current):
    current, trace, first_order = dict(recorded), [], []
    for _ in range(BUDGET):
        issue, ranked = _select(training, current, set(current) - set(trace), current=use_current)
        if issue is None:
            break
        if not trace:
            first_order = [p.feature for p in ranked]
        if issue.kind != "challenge" or current[issue.feature] is not issue.basis["recorded"]:
            raise AssertionError("not an audit of a settled claim")
        current[issue.feature] = measure(issue.feature, len(trace))
        trace.append(issue.feature)
    return trace, first_order


def _frequency(training, recorded):
    def priority(f):
        votes = [row[f] for row in training.values() if f in row]
        opposition = votes.count(not recorded[f]) / len(votes) if votes else .5
        return -opposition, f
    return sorted(recorded, key=priority)


def score(case, recorded, order, bad_first=False):
    if len(order) != len(set(order)) or not set(order) <= recorded.keys():
        raise AssertionError("invalid recheck")
    wrong = {f for f, v in recorded.items() if case.available[f] != v}
    final = dict(recorded)
    for i, f in enumerate(order):
        final[f] = case.available[f] ^ (bad_first and i == 0)
    remaining = {f for f, v in final.items() if case.available[f] != v}
    return {"queries": len(order), "first_hit": int(bool(order) and order[0] in wrong),
            "hit": len(wrong.intersection(order)), "repaired": len(wrong - remaining),
            "new": len(remaining - wrong), "remaining": len(remaining), "brier": _brier(case, final)}


def random_control(case, recorded, k, bad_first):
    """Exact expectation. Collapse orders that make identical changes and have identical hits."""
    wrong = {f for f in recorded if recorded[f] != case.available[f]}
    groups = Counter()
    examples = {}
    for order in permutations(sorted(recorded), k):
        key = (order[0] if order and bad_first else None, tuple(i for i, f in enumerate(order) if f in wrong))
        groups[key] += 1
        examples[key] = order
    weighted = [(count, score(case, recorded, examples[key], bad_first)) for key, count in groups.items()]
    return {metric: sum(n * row[metric] for n, row in weighted) / sum(groups.values()) for metric in weighted[0][1]}


def evaluate(case, mode, *, current=False):
    recorded = _initial(case, mode)
    bad = mode == "bad_review"
    trace, first = _audit(case.training, recorded, lambda f, i: case.available[f] ^ (bad and i == 0),
                          use_current=current)
    k = len(trace)
    frequency = _frequency(case.training, recorded)
    fixed = list(dict.fromkeys(first + frequency))
    result = {name: score(case, recorded, order, bad)
              for name, order in (("passive", []), ("active", trace), ("frequency", frequency[:k]),
                                  ("static", fixed[:k]))}
    result["random"] = random_control(case, recorded, k, bad)
    if any(abs(row["queries"] - k) > 1e-12 for name, row in result.items() if name != "passive"):
        raise AssertionError("unmatched cost")
    return result


def summarize(results):
    report = {"targets": len(results), "no_query": sum(not r["active"]["queries"] for r in results)}
    for arm in results[0]:
        report[arm] = {k: (fmean if k == "brier" else sum)(r[arm][k] for r in results)
                       for k in results[0][arm]}
    return report


def discovery(case, *, current=False):
    """One prospectively hidden test, compared to drawing a testable law uniformly."""
    hidden = set(random.Random(case.seed + 709000).sample(sorted(case.available), len(case.available) // 2))
    known = {f: v for f, v in case.available.items() if f not in hidden}
    issue, ranked = _select(case.training, known, hidden, current=current)
    if not issue:
        return {"queries": 0, "competing": 0, "refuted": 0, "random_refuted": 0., "any_refuted": 0,
                "retired": 0}
    if issue.kind != "counterexample":
        raise AssertionError("a hidden observation leaked")
    observed = case.available[issue.feature]
    report = assess(issue, observed)
    defeated = [r for r in report["rule_checks"] if r["refuted"]]
    # The previously unseen target is now a peer. Try the same implication on a fresh object.
    observed_rows = {**case.training, "已核实": {**known, issue.feature: observed}}
    for rule in defeated:
        next_issue, _ = _select(observed_rows, {rule["cue"]: rule["positive"]}, {issue.feature}, current=current)
        if next_issue:
            raise AssertionError("counterexample failed to retire its universal rule")
    return {"queries": 1, "competing": int(ranked[0].competing),
            "refuted": int(report["verdict"] == "refuted"),
            "random_refuted": fmean(case.available[p.feature] != p.claim for p in ranked),
            "any_refuted": int(bool(defeated)), "retired": len(defeated)}


def study(suite, file=None, *, current=False):
    if file:
        title, groups = external_cases(file.read_bytes())
    else:
        title = suite
        groups = {s: synthetic(s, replication=suite == "replication") for s in SUITES[suite]}
    modes = ["corrupt", "clean", "bad_review", "three", "extended", "discovery"]
    if not file:
        modes.append("shuffle")
    for mode in modes:
        rows, better, worse = [], 0, 0
        for seed, cases in sorted(groups.items()):
            if mode == "shuffle":
                cases = synthetic(seed, replication=suite == "replication", shuffle=True)
            if mode == "discovery":
                rows.extend(discovery(case, current=current) for case in cases)
                continue
            results = [evaluate(case, mode, current=current) for case in cases]
            rows.extend(results)
            group = summarize(results)
            delta = group["active"]["remaining"] - group["random"]["remaining"]
            better += int(delta < -1e-10)
            worse += int(delta > 1e-10)
        if mode == "discovery":
            stats = {"targets": len(rows), **{key: sum(row[key] for row in rows) for key in rows[0]}}
        else:
            stats = {**summarize(rows), "groups_better": better, "groups_worse": worse}
        meta = {"current": True} if current else {}
        print(json.dumps({"dataset": title, "condition": mode, "groups": len(groups), **meta, "summary": stats},
                         allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    option = parser.add_mutually_exclusive_group()
    option.add_argument("--suite", choices=tuple(SUITES), default="dev")
    option.add_argument("--file", type=Path, help="已校验的 zoo.data、flag.data 或 digits.csv.gz")
    parser.add_argument("--current", action="store_true", help="用当前完整排序复测，默认保留首版对照")
    args = parser.parse_args()
    study(args.suite, args.file, current=args.current)
