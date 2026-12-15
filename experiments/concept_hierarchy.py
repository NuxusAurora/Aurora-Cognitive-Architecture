"""Controlled, paired comparisons of induced and parameter-only concept paths."""
import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import random
import tempfile

import torch

from brain.concept_explanation import explain_concepts
from brain.concept_training import consolidate_concepts
from brain.concept_weights import load_concepts
from .concept_cases import CONFIRMATION, DEVELOPMENT, NOVEL, REGRESSION, controlled, nested, regression
from .concept_cold import cold_answers
from .concept_transfer import check, shuffled, train


OVERVIEW = "我测试过的作品可以怎么分层？"


def observed(answer):
    if answer["kind"] == "unknown":
        check(not answer["findings"], "unknown with findings")
        return ()
    item, = answer["findings"]
    check(not item["category"] and item["path"][-1] == item["peers"], "path or label mismatch")
    return tuple(tuple(members) for members in item["path"])


def path_agreement(induced, cold):
    """Count the same decision even if both methods make the same error."""
    check(len(induced) == len(cold), "incomplete comparisons")
    return sum(observed(a) == observed(b) for a, b in zip(induced, cold))


def score(cases, answers):
    check(len(cases) == len(answers), "incomplete answers")
    rows = defaultdict(lambda: {"total": 0, "exact": 0, "refused": 0, "wrong": 0})
    for case, answer in zip(cases, answers):
        prediction = observed(answer)
        row = rows[case.kind]
        row["total"] += 1
        row["exact"] += prediction == case.path
        row["refused"] += not prediction
        row["wrong"] += bool(prediction) and prediction != case.path
    return dict(rows)


def measured(root, seed, rows, cases):
    """Finish training and export before sending questions to an isolated reader."""
    path = root / "train" / "memory"
    teacher = train(path, random.Random(seed), rows)
    snapshot = root / "cold" / "parameters"
    report = consolidate_concepts(path, snapshot)
    student = load_concepts(snapshot)
    questions = [q.text() for q in cases]
    cold = cold_answers(snapshot, questions)
    check(cold == [student.answer(q) for q in questions], "restart")
    expected = {q.path[:i + 1] for q in cases for i in range(len(q.path))}
    actual = {tuple(tuple(g) for g in f["path"]) for f in teacher.answer(OVERVIEW)["findings"]}
    induced = [teacher.answer(q.text(hierarchical=True)) for q in cases]
    scores = {"induction": score(cases, induced), "weights": score(cases, cold)}
    summary = {k: v for k, v in report.items() if k not in {"source_sha256", "sha256", "path"}}
    summary.update(source_bytes=path.stat().st_size, nodes_expected=len(expected),
                   missing=len(expected - actual), extra=len(actual - expected),
                   cold_agreement=len(cold), path_agreement=path_agreement(induced, cold), **scores)
    summary["passed"] = actual == expected and all(
        r["total"] == r["exact"] for method in scores.values() for r in method.values())
    return summary, snapshot, teacher


def intervention(snapshot, cases):
    positive = next(q for q in cases if q.kind == "fine" and len(q.path) > 1)
    negative = next(q for q in cases if q.kind == "sibling")
    control = next(q for q in cases if q.kind == "fine" and q.path[0] != positive.path[0])
    yes = explain_concepts(snapshot, positive.text(), intervene=True, control=control.text())
    no = explain_concepts(snapshot, negative.text())
    trial = yes["intervention"]
    check(trial["names_unchanged"] and trial["before"] == trial["restored"], "restore")
    check(observed(yes["answer"]) == positive.path and not observed(no["answer"]), "accept / reject")

    def series(key):
        return [(trial[phase][key]["fixed_margin"], trial[phase][key]["answer"]["kind"])
                for phase in ("before", "changed", "restored")]

    changed = observed(trial["changed"]["target"]["answer"])
    return {"positive": positive.text(), "negative": negative.text(), "control": control.text(),
            "units": len(trial["units"]), "focus": {k: yes["focus"][k] for k in ("feature", "level", "title")},
            "errors": [r["focus"]["error"] for r in (yes, no)], "target": series("target"),
            "target_changed": trial["changed"]["target"]["answer"] != trial["before"]["target"]["answer"],
            "target_after": changed, "correct_prefix": bool(changed) and changed == positive.path[:len(changed)],
            "control_unchanged": trial["changed"]["control"]["answer"] == trial["before"]["control"]["answer"],
            "unrelated": series("control")}


@torch.no_grad()
def lesions(snapshot, held, mapping):
    original = load_concepts(snapshot)
    names = original.names()
    model = deepcopy(original)
    model.members.zero_()
    model.member_bias.zero_()
    check(model.names() == names, "spelling changed")
    erased = [model.answer(q.text()) for q in held]
    model = deepcopy(original)
    # Move all membership connections to the next cohort. Do not touch the
    # alphabet of names, familiarity check or the feature encoder.
    dest = [names.index(mapping[n]) for n in names]
    model.members[:, dest] = original.members
    model.member_bias[:, dest] = original.member_bias
    moved = [model.answer(q.text()) for q in held]
    check(model.names() == names, "spelling changed")
    # Change only the second-level rows for two sibling cohorts. The parent
    # output and all other leaves remain untouched.
    model = deepcopy(original)
    children = sorted({q.path[-1] for q in held if len(q.path) == 2})
    left, right = children
    exchange = dict(zip(left + right, right + left))
    indices = [names.index(exchange.get(n, n)) for n in names]
    model.members[1] = original.members[1, indices]
    model.member_bias[1] = original.member_bias[1, indices]
    check(model.names() == names, "spelling changed")
    targeted = parents = controls = 0
    for case in held:
        path = observed(model.answer(case.text()))
        if len(case.path) == 2:
            parents += path[:1] == case.path[:1]
            targeted += path == case.moved(exchange).path and path != case.path
        else:
            controls += path == case.path
    affected = sum(len(q.path) == 2 for q in held)
    check(targeted == parents == affected and controls == len(held) - affected, "selective transfer")
    return {"cleared": score(held, erased)["fine"], "original_after_swap": score(held, moved)["fine"],
            "fine_only": {"changed": targeted, "parents_preserved": parents, "other_preserved": controls},
            "expected_after_swap": score([q.moved(mapping) for q in held], moved)["fine"]}


def historical(root, seed, size):
    rows, probes, rotation = regression(seed, size)
    tests = controlled(rows, probes)
    held = [q for q in tests if q.kind == "fine"]
    summary, snapshot, teacher = measured(root / "original", seed, rows, tests)
    flat = [teacher.answer(q.text())["findings"] for q in held]
    baseline = sum([row["peers"] for row in result] == [list(q.path[-1])] for result, q in zip(flat, held))
    lesion = lesions(snapshot, held, rotation)
    changed = {rotation[name]: values for name, values in rows.items()}
    moved, _, _ = measured(root / "moved", seed, changed, [q.moved(rotation) for q in held])
    null_rows = shuffled(random.Random(seed), rows)
    null = train(root / "null" / "train" / "memory", random.Random(seed), null_rows)
    null_answers = [null.answer(q.text(hierarchical=True)) for q in held]
    null_nodes = len(null.answer(OVERVIEW)["findings"])
    null_rejected = sum(a["kind"] == "unknown" for a in null_answers)
    n = len(held)
    summary.update(flat_exact=baseline, flat_refused=sum(not r for r in flat),
                   shuffled={"nodes": null_nodes, "refused": null_rejected, "total": n}, moved=moved["weights"],
                   lesions=lesion, intervention=intervention(snapshot, tests))
    summary["passed"] &= (moved["passed"] and null_rejected == n and not null_nodes
                          and lesion["cleared"]["refused"] == lesion["expected_after_swap"]["exact"] == n
                          and not lesion["original_after_swap"]["exact"])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("regression", "dev", "confirm"), default="regression")
    args = parser.parse_args()
    torch.set_num_threads(1)
    suite = {"regression": REGRESSION, "dev": DEVELOPMENT, "confirm": CONFIRMATION}[args.suite]
    passed = True
    for seed, layout in suite:
        for i in range(1 if args.suite == "regression" else 4):
            current = seed + 100000 * i
            with tempfile.TemporaryDirectory() as tmp:
                if args.suite == "regression":
                    result = historical(Path(tmp), current, layout)
                else:
                    rows, probes = nested(current, layout)
                    result, _, _ = measured(Path(tmp), current, rows, controlled(rows, probes))
            print(json.dumps({"suite": args.suite, "seed": current, **result},
                             ensure_ascii=False, allow_nan=False), flush=True)
            passed &= result["passed"]
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
