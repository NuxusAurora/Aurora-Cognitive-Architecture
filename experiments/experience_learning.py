"""End-to-end self-supervised induction. Train, reload, then give questions to a separate process."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import tempfile

import torch

from brain.experience_weights import load_experiences
from .concept_cases import DEVELOPMENT, REGRESSION, controlled, nested, regression
from .concept_cold import cold_answers, isolated_fit
from .concept_hierarchy import observed
from .concept_transfer import check, shuffled, train
from .experience_audit import ablations, analytic_heads, baselines, first_error, scores
from .experience_cases import controls, thin, worlds


DEVELOP = ((3900, (6, 6), 2, 3), (3901, (6, 8), 2, 4), (3905, (6, 6), 3, 3),
           (3921, (8, 6, 8), 2, 4), (8911, (6, 8), 2, 4), (8905, (6, 8), 2, 4))
CONFIRM = tuple((73001 + i, shape, count, pairs) for i, (shape, count, pairs) in enumerate(
    [((6, 6), 2, 3), ((6, 8), 2, 4), ((8, 8), 2, 3), ((8, 6), 3, 4),
     ((6, 6, 8), 2, 3), ((8, 6, 8), 2, 4)] * 2))
REPLICATION = tuple((88001 + i, shape, count, pairs) for i, (shape, count, pairs) in enumerate(
    [((6, 6), 2, 3), ((6, 8), 2, 4), ((8, 6), 3, 4), ((6, 8, 6), 2, 3)] * 2))


def fit(root, seed, rows, *, refine=False, checks=None, corroborate=False, details=False):
    """Write using the normal learning session, check exact recall, detach both snapshots."""
    memory = root / "train" / "memory"
    train(memory, random.Random(seed), rows, checks=checks)
    candidate = root / "fit" / "snapshot"
    report = isolated_fit(root / "eval" / memory.name, candidate, refine=refine, evidence=checks is not None,
                          corroborate=corroborate, details=details)
    summary = {k: v for k, v in report.items() if k not in {"source_sha256", "path", "sha256"}}
    summary["source_bytes"] = memory.stat().st_size
    canonical = json.dumps({name: sorted(row) for name, row in rows.items()}, sort_keys=True)
    summary["observations_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    if checks is not None:
        canonical = json.dumps({name: sorted(row) for name, row in checks.items()}, sort_keys=True)
        summary["checks_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    if report["status"] != "published":
        return summary, None
    snapshot = root / "cold" / "snapshot"
    snapshot.parent.mkdir()
    snapshot.write_bytes(candidate.read_bytes())
    return summary, snapshot


def read(snapshot, cases):
    questions = [q.text() for q in cases]
    cold = cold_answers(snapshot, questions, experience=True)
    model = load_experiences(snapshot)
    stops = []
    for text, answer in zip(questions, cold):
        trace = {}
        check(model.answer(text, trace=trace) == answer, "cold mismatch")
        stops.append(trace["stop"])
    return model, cold, stops


def measure(seed, rows, cases, *, intervene=False, refine=False):
    with tempfile.TemporaryDirectory() as tmp:
        report, snapshot = fit(Path(tmp), seed, rows, refine=refine)
        report["scheduled"] = Counter(q.kind for q in cases)
        report["baselines"] = baselines(rows, cases)
        if snapshot is None:
            return report, []
        model, answers, stops = read(snapshot, cases)
        report.update(cold=len(answers), stops=Counter(stops), results=scores(cases, answers, stops),
                      first_error=first_error(cases, answers))
        other = analytic_heads(model)
        for q, answer in zip(cases, answers):
            alternate = other.answer(q.text())
            row = report["baselines"][q.kind]
            row["analytic_agree"] += answer == alternate
            row["analytic_exact"] += observed(alternate) == q.path
        if intervene:
            report["ablation"] = ablations(snapshot, model, cases, answers)
        return report, [observed(answer) for answer in answers]


def paired(seed, shape, count, pairs, *, refine=False):
    variants = worlds(seed, (shape,) * count, pairs)
    rows, probes = variants["original"]
    tests = controls(rows, probes)
    base, initial = measure(seed, rows, tests, intervene=True, refine=refine)
    moved, changed = variants["parents"]
    parents, after = measure(seed, moved, changed, refine=refine)
    crossed, conflicts = variants["cues"]
    negatives = [q for q in tests if q.kind == "other_root"]
    fine = [q for q in probes if q.kind.endswith("fine")]
    check(len(negatives) == len(fine), "unpaired negatives")
    repaired = []
    for q, original in zip(negatives, fine):
        check(q.name == original.name, "unpaired titles")
        support = {n for n, features in crossed.items() if features.intersection(q.features)}
        check(support <= set(original.path[-1]) and not any(set(q.features) <= fs for fs in crossed.values()),
              "invalid cue exchange")
        repaired.append(replace(q, kind="repaired", path=original.path))
    broken = [replace(q, kind="broken") for q in conflicts if not q.path]
    cues, reversed_answers = measure(seed, crossed, broken + repaired, refine=refine)
    total = len(fine)
    joint = {"questions": len(probes), "fine": total}
    if initial and after:
        joint["both_parents"] = sum(first == q.path and last == new.path
                                    for q, new, first, last in zip(probes, changed, initial, after))
    if initial and reversed_answers:
        by_case = dict(zip(tests, initial))
        joint["both_flips"] = sum(
            by_case[q] == q.path and not by_case[neg] and not reversed_answers[i]
            and reversed_answers[i + total] == q.path for i, (q, neg) in enumerate(zip(fine, negatives)))
    return {"original": base, "parents": parents, "cues": cues, "joint": joint}


def stress(seed, shape=(6, 8), count=2, pairs=4, *, refine=False, null=False):
    rows, probes = worlds(seed, (shape,) * count, pairs)["original"]
    tests = [q for q in controls(rows, probes) if q in probes or q.kind in ("sibling", "other_root")]
    result = {}
    for rate in (0., 0.05, 0.1, 0.2):
        sample = thin(rows, seed + 30000, rate)
        check(all(sample.values()), "entire work missing")
        report, _ = measure(seed, sample, tests, refine=refine)
        report["vanished_cues"] = sum(not any(f in r for r in sample.values())
                                      for q in probes for f in q.features)
        result[str(rate)] = report
    if null:
        noise = shuffled(random.Random(seed + 60000), rows)
        expected = [replace(q, kind="null", path=()) for q in probes]
        result["shuffled"], _ = measure(seed, noise, expected, refine=refine)
    return result


def _summary(reports):
    totals = {}
    for conditions in reports:
        for condition, report in conditions.items():
            if condition == "joint":
                totals.setdefault(condition, Counter()).update(report)
                continue
            out = totals.setdefault(condition, {"status": Counter(), "cold": 0, "scheduled": Counter(),
                                                "results": defaultdict(Counter), "baselines": defaultdict(Counter),
                                                "ablations": Counter()})
            out["status"][report["status"]] += 1
            out["cold"] += report.get("cold", 0)
            out["scheduled"].update(report["scheduled"])
            for key in ("results", "baselines"):
                for name, row in report.get(key, {}).items():
                    out[key][name].update(row)
            out["ablations"].update({k: v for k, v in report.get("ablation", {}).items() if isinstance(v, int)})
    return totals


def studies(suite, *, refine=False):
    if suite == "replication":
        for spec in REPLICATION:
            yield spec[0], stress(*spec, refine=refine, null=True)
    elif suite == "stress":
        for seed in range(76031, 76039):
            yield seed, stress(seed, refine=refine)
    elif suite == "regression":
        for seed, size in REGRESSION:
            rows, probes, _ = regression(seed, size)
            report, _ = measure(seed, rows, controlled(rows, probes), refine=refine)
            null = shuffled(random.Random(seed), rows)
            expected = [replace(q, kind="null", path=()) for q in probes if q.kind == "fine"]
            noise, _ = measure(seed, null, expected, refine=refine)
            yield seed, {"overlap": report, "shuffled": noise}
        for seed, shape in DEVELOPMENT:
            rows, probes = nested(seed, shape)
            report, _ = measure(seed, rows, controlled(rows, probes), refine=refine)
            yield seed, {"nested": report}
    else:
        specs = {"smoke": DEVELOP[:1], "dev": DEVELOP, "confirm": CONFIRM}
        for spec in specs[suite]:
            yield spec[0], paired(*spec, refine=refine)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("smoke", "dev", "confirm", "stress", "regression", "replication"),
                        default="smoke")
    parser.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = []
    settings = {"suite": args.suite, "refine": args.refine}
    for seed, report in studies(**settings):
        print(json.dumps({"seed": seed, **settings, **report}, allow_nan=False), flush=True)
        results.append(report)
    totals = _summary(results)
    print(json.dumps({**settings, "summary": totals}, allow_nan=False), flush=True)
    # These are measurements. Scientific misses remain in the report. An actual
    # publication error fails the run even though other subjects have been tested.
    if any(s["status"]["unpublished"] for k, s in totals.items() if k != "joint"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
