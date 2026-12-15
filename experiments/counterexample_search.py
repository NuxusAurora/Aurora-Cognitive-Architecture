"""One measurement for the whole group. Choose the object before revealing any test values."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
from statistics import fmean

from brain.falsification import assess, select
from .active_inquiry import external_cases, synthetic
from .active_falsification import _select
from .global_review import _observations


SUITES = {"dev": range(53001, 53025), "confirm": range(291001, 291257),
          "replication": range(301001, 301257)}


def _choose(training, visible, feature):
    data = _observations({**training, **visible})
    blocked = {("profile", n, f) for n in data.names for f in data.terms if n not in visible or f != feature}
    ranked = []
    picked = select(data, attempted=blocked, ranking=ranked)
    if picked is None:
        return None, None, []
    original = select(data, attempted=blocked, seek_exceptions=False)
    if not original or any(p.recorded is not None or p.target not in visible or p.feature != feature for p in ranked):
        raise AssertionError("illegal audit or change to the set of testable hypotheses")
    return picked, original, ranked


def evaluate(named, feature):
    result = dict(rounds=1, queries=0, choices=0, multiple=0, changed=0, opposition=0, refuted=0,
                  original=0, random=0., possible=0, gained=0, lost=0, retired=0)
    training = next(iter(named.values())).training
    candidates = {n: c for n, c in named.items() if feature in c.available}
    if set(candidates) & training.keys() or any(c.training != training or c.available.keys() & c.sealed.keys()
                                              for c in candidates.values()):
        raise ValueError("对象、参照或留出范围不一致。")
    if not candidates:
        return result
    visible = {n: {k: v for k, v in c.available.items() if k != feature} for n, c in candidates.items()}
    picked, original, ranked = _choose(training, visible, feature)
    if not picked:
        return result

    # Nothing above this line can compare with a hidden answer.
    actual = {n: c.available[feature] for n, c in candidates.items()}
    hits = [p.claim != actual[p.target] for p in ranked]
    outcome = assess(picked, actual[picked.target])
    hit = outcome["verdict"] == "refuted"
    previous = original.basis["claim"] != actual[original.target]
    if hit:
        rule = outcome["rule_checks"][0]
        evidence = {**training, picked.target: candidates[picked.target].available}
        retry, _ = _select(evidence, {rule["cue"]: rule["positive"]}, {feature}, current=True)
        if not rule["refuted"] or retry:
            raise AssertionError("refuted law remained eligible on a fresh object")
    result.update(queries=1, choices=len(ranked), multiple=int(len(ranked) > 1),
                  changed=int(original.key != picked.key), opposition=int("opposition" in picked.basis),
                  refuted=int(hit), original=int(previous), random=fmean(hits), possible=int(any(hits)),
                  gained=int(hit and not previous), lost=int(previous and not hit), retired=int(hit))
    return result


def _group(seed, cases):
    rng = random.Random(seed + 651122)
    result = Counter()
    for start in range(0, len(cases), 8):
        block = cases[start:start + 8]
        names = [f"候选{i}" for i in range(len(block))]
        rng.shuffle(names)
        named = dict(zip(names, block))
        for feature in sorted(set().union(*(c.available for c in block))):
            result.update(evaluate(named, feature))
    return result


def study(suite, file=None):
    if file is not None:
        title, groups = external_cases(file.read_bytes())
    else:
        title = suite
        groups = {s: synthetic(s, replication=suite == "replication") for s in SUITES[suite]}
    totals = Counter()
    for seed, cases in sorted(groups.items()):
        row = _group(seed, cases)
        totals.update(row)
        for base in ("original", "random"):
            delta = row["refuted"] - row[base]
            totals["above_" + base] += int(delta > 1e-10)
            totals["below_" + base] += int(delta < -1e-10)
    print(json.dumps({"dataset": title, "groups": len(groups), **totals}, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--suite", choices=tuple(SUITES), default="dev")
    mode.add_argument("--file", type=Path, help="已校验的 zoo.data、flag.data 或 digits.csv.gz")
    opts = parser.parse_args()
    study(opts.suite, opts.file)
