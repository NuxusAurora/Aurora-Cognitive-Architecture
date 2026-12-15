"""Score never-requested attributes after equally many observations. No facts are published."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import gzip
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import random
from statistics import fmean

from brain.curiosity import Observations, rank_tests, screen_tests


BUDGET = 3
RANDOM_TRIALS = 20
TARGET = "待测"
ANCHOR = "同行"
ARMS = ("passive", "random", "uncertainty", "static", "active")
SUITES = {"dev": range(4101, 4105), "confirm": range(151001, 151025),
          "replication": range(161001, 161025), "check": range(171001, 171025),
          "repeat": range(181001, 181025)}
DIGITS = "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8"


@dataclass(frozen=True)
class Case:
    seed: int
    training: dict[str, dict[str, bool]]
    available: dict[str, bool]
    sealed: dict[str, bool]


def synthetic(seed, *, replication=False, shuffle=False):
    rng = random.Random(seed)
    codes = iter(map(str, rng.sample(range(10000000, 99999999), 200)))
    held = [next(codes) for _ in range(3)]
    counts = (2, 3, 4) if replication else (3, 3, 3)
    cues = {next(codes): i for i, count in enumerate(counts) for _ in range(count)}
    noise = [next(codes) for _ in range(9 if replication else 6)]
    combinations = list(product((False, True), repeat=3))

    def draw(bits):
        rate = .10 if replication else .05
        return {**{name: bits[i] ^ (rng.random() < rate) for name, i in cues.items()},
                **{name: rng.random() < .5 for name in noise}}

    records = {}
    for bits in combinations:
        for _ in range(8 if replication else 6):
            row = {**dict(zip(held, bits)), **draw(bits)}
            records[next(codes)] = {k: v for k, v in row.items() if not replication or rng.random() >= .15}
    if shuffle:
        permute = random.Random(seed + 1_000_000)
        for k in [*held, *cues, *noise]:
            column = [row.pop(k, None) for row in records.values()]
            permute.shuffle(column)
            for row, value in zip(records.values(), column):
                if value is not None:
                    row[k] = value
    return [Case(10 * seed + i, records, draw(bits), dict(zip(held, bits)))
            for i, bits in enumerate(combinations)]


def external_folds(pairs):
    """Connected components under equal names OR equal observed Boolean profiles."""
    blocks, known = {}, {}
    for i, (name, vector) in enumerate(pairs):
        keys = (name, vector)
        members = {i}
        for old in {known[k] for k in keys if k in known}:
            members.update(blocks.pop(old))
        blocks[i] = members
        for member in members:
            for key in pairs[member]:
                known[key] = i
    groups = list(blocks.values())
    random.Random(18413).shuffle(groups)
    sizes, folds = [0, 0], [None] * len(pairs)
    for block in sorted(groups, key=len, reverse=True):
        index = int(sizes[0] > sizes[1])
        sizes[index] += len(block)
        for i in block:
            folds[i] = index
    return folds


def digit_batches(rows):
    """Separate blocks of 96 peers and 48 targets. Discard the class before splitting."""
    profiles = list(dict.fromkeys(tuple(x >= 8 for x in row[:64]) for row in rows))
    if len(profiles) < 4 * 144:
        raise ValueError("手写数字的独立样本不足。")
    rng = random.Random(193101)
    rng.shuffle(profiles)
    batches = defaultdict(list)
    for batch in range(4):
        codes = list(map(str, rng.sample(range(10000000, 99999999), 64)))
        start = batch * 144
        records = [dict(zip(codes, row)) for row in profiles[start:start + 144]]
        training = {str(i): row for i, row in enumerate(records[:96])}
        for i, row in enumerate(records[96:]):
            held = rng.sample(codes, 3)
            batches[batch].append(Case(194201 + start + i, training,
                                       {k: v for k, v in row.items() if k not in held},
                                       {k: row[k] for k in held}))
    return batches


def external_cases(raw):
    if raw.startswith(b"\x1f\x8b"):
        plain = gzip.decompress(raw)
        if sha256(plain).hexdigest() != DIGITS:
            raise ValueError("请使用已核对的 digits.csv.gz。")
        return "Digits", digit_batches([list(map(int, line.split(b","))) for line in plain.splitlines()])
    from .experience_external import _DIGEST as zoo
    from .evidence_flags import _DIGEST as flags, _BINARY
    digest = sha256(raw).hexdigest()
    if digest == zoo:
        name, indices = "Zoo", [i for i in range(1, 17) if i != 13]
    elif digest == flags:
        name, indices = "Flags", _BINARY
    else:
        raise ValueError("请使用已核对的 UCI zoo.data、flag.data 或 digits.csv.gz。")
    data = [line.split(",") for line in raw.decode("ascii").splitlines()]
    pairs = [(r[0], tuple(int(r[k]) for k in indices)) for r in data]
    if not all(x in (0, 1) for _, vector in pairs for x in vector):
        raise ValueError("非布尔属性。")
    folds = external_folds(pairs)
    codes = list(map(str, random.Random(18421).sample(range(10000000, 99999999), len(indices))))
    rows = [dict(zip(codes, map(bool, vector))) for _, vector in pairs]
    cases = defaultdict(list)
    for i, row in enumerate(rows):
        held = random.Random(18451 + i).sample(codes, BUDGET)
        training = {str(j): r for j, r in enumerate(rows) if folds[i] != folds[j]}
        cases[folds[i]].append(Case(18471 + i, training, {k: v for k, v in row.items() if k not in held},
                                    {k: row[k] for k in held}))
    return name, cases


def _visible(training):
    yes = {name: {ANCHOR} | {k for k, v in row.items() if v} for name, row in training.items()}
    no = {name: {k for k, v in row.items() if not v} for name, row in training.items()}
    return Observations({**yes, TARGET: {ANCHOR}}, {**no, TARGET: set()})


def _rank(current, allowed, sparse, *, screen=False):
    ranked = rank_tests(current, sparse=sparse, excluded=set(current.terms) - allowed)
    if screen:
        ranked, _ = screen_tests(current, ranked)
    return [t.feature for _, t in ranked]


def _run(training, allowed, observe, policy, budget, rng, *, screen=False):
    """No access to unasked values or scoring targets. Only the evaluator knows their truth."""
    data = _visible(training)
    current = data.compare(TARGET)
    if current is None:
        raise ValueError("没有可比较的对象。")
    order = _rank(current, allowed, True)
    if policy == "random":
        rng.shuffle(order)
    trace, snapshots = [], [current]
    for step in range(min(budget, len(order))):
        available = set(order).difference(trace)
        if policy in ("active", "unfiltered"):
            ranked = _rank(current, available, step == 0, screen=screen and policy == "active")
            if not ranked:
                break
            feature = ranked[0]
        elif policy == "uncertainty":
            predicted = current.predict()
            feature = min(available, key=lambda f: (round(abs(.5 - predicted[f]), 12), f))
        else:
            feature = order[step]
        if feature not in available:
            raise AssertionError("invalid or repeated question")
        answer = observe(feature, step)
        trace.append(feature)
        (data.yes if answer else data.no)[TARGET].add(feature)
        current = data.compare(TARGET)
        snapshots.append(current)
    return trace, snapshots


def _score(snapshots, sealed):
    loss, entropy = [], []
    for snapshot in snapshots:
        prediction = snapshot.predict()
        loss.append(fmean((prediction.get(k, .5) - v) ** 2 for k, v in sealed.items()))
        entropy.append(-math.fsum(w * math.log2(w) for w in snapshot.weights))
    return loss, entropy


def evaluate(case, *, misled=False, screen=False):
    """Fix the same hidden outcomes across policies. Pair controls by actual cost."""
    if case.available.keys() & case.sealed.keys() or len(case.sealed) != 3:
        raise ValueError("留出的三项属性不能被询问。")

    def observe(feature, step):
        return case.available[feature] ^ (misled and step == 0)

    result = {}
    rng = random.Random(case.seed)
    policies = ["active", "passive", "random", "uncertainty", "static"]
    if screen:
        policies.append("unfiltered")
    for arm in policies:
        adaptive = arm in ("active", "unfiltered")
        budget = BUDGET if adaptive else 0 if arm == "passive" else result["active"]["queries"]
        losses, entropies, traces = [], [], []
        for _ in range(RANDOM_TRIALS if arm == "random" else 1):
            trace, states = _run(case.training, set(case.available), observe, arm, budget, rng, screen=screen)
            if len(trace) != budget and not adaptive:
                raise AssertionError("unmatched budget")
            loss, entropy = _score(states, case.sealed)
            losses.append(loss + [loss[-1]] * (BUDGET - len(trace)))
            entropies.append(entropy + [entropy[-1]] * (BUDGET - len(trace)))
            traces.append(trace)
        result[arm] = {"queries": len(traces[0]), "trace": traces,
                       "loss": list(map(fmean, zip(*losses))), "entropy": list(map(fmean, zip(*entropies)))}
    return result


def summary(results):
    report = {"targets": len(results), "arms": {}, "vs_active": {}}
    screened = "unfiltered" in results[0]
    for arm in ARMS + (("unfiltered",) if screened else ()):
        measurements = [case[arm] for case in results]
        report["arms"][arm] = {
            "queries": sum(m["queries"] for m in measurements),
            "brier": list(map(fmean, zip(*(m["loss"] for m in measurements)))),
            "peer_entropy": list(map(fmean, zip(*(m["entropy"] for m in measurements)))),
            "lower_entropy_higher_loss": sum(m["entropy"][-1] < m["entropy"][0] - 1e-12
                                             and m["loss"][-1] > m["loss"][0] + 1e-12 for m in measurements)}
        if screened:
            report["arms"][arm]["query_counts"] = [sum(m["queries"] == n for m in measurements)
                                                     for n in range(BUDGET + 1)]
        if arm != "active":
            deltas = [case["active"]["loss"][-1] - case[arm]["loss"][-1] for case in results]
            report["vs_active"][arm] = {"active_better": sum(d < -1e-12 for d in deltas),
                                         "active_worse": sum(d > 1e-12 for d in deltas),
                                         "active_minus_control": fmean(deltas)}
    return report


def study(suite, file=None, *, screen=False):
    if file:
        name, groups = external_cases(file.read_bytes())
        conditions = {name: groups}
    else:
        seeds = SUITES[suite]
        sparse = suite in ("replication", "repeat")
        conditions = {mode: {seed: synthetic(seed, replication=sparse, shuffle=mode == "shuffle")
                             for seed in seeds} for mode in ("normal", "shuffle", "misled")}
    for mode, groups in conditions.items():
        reports, all_cases = [], []
        for group, cases in sorted(groups.items()):
            results = [evaluate(case, misled=mode == "misled", screen=screen) for case in cases]
            stats = summary(results)
            reports.append(stats)
            all_cases.extend(results)
            print(json.dumps({"condition": mode, "group": group, **stats}, allow_nan=False), flush=True)
        stats = summary(all_cases)
        for arm, comparison in stats["vs_active"].items():
            delta = [r["vs_active"][arm]["active_minus_control"] for r in reports]
            comparison.update(groups_better=sum(d < -1e-12 for d in delta), groups_worse=sum(d > 1e-12 for d in delta))
        print(json.dumps({"condition": mode, "groups": len(groups), "summary": stats}, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--suite", choices=tuple(SUITES), default="dev")
    mode.add_argument("--file", type=Path, help="未修改的 zoo.data、flag.data 或 digits.csv.gz")
    parser.add_argument("--screen", action="store_true", help="启用问前关联检查，同时保留原策略作对照")
    args = parser.parse_args()
    study(args.suite, args.file, screen=args.screen)


if __name__ == "__main__":
    main()
