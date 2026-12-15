"""Reverse one-off observations while holding generalization inputs fixed."""
import argparse
from collections import Counter, defaultdict
from itertools import permutations
import json
from pathlib import Path
import tempfile

import torch

from brain.dual_explanation import explain_dual
from brain.dual_weights import load_dual
from .concept_cold import cold_answers
from .concept_transfer import check
from .evidence_audit import scores
from .evidence_cases import panel
from .experience_learning import fit


CONFIRM = ((126001, 8, False), (126002, 10, False), (126003, 8, True), (126004, 10, True))
REPLICATION = ((138301, 8, False), (138302, 12, False), (138303, 8, True), (138304, 12, True))


def variants(seed, private, triple):
    rows, checks, probes = panel(seed, private, 2, context=5, triple=triple)["both"]
    names = sorted(rows)
    frequency = Counter(f for row in rows.values() for f in row)
    rare = {}
    for name, row in rows.items():
        rare[name], = [f for f in row if frequency[f] == 1]
    changed = {n: row.copy() for n, row in rows.items()}
    for i in range(0, len(names) // 2, 2):
        a, b = names[i:i + 2]
        changed[a] = (rows[a] - {rare[a]}) | {rare[b]}
        changed[b] = (rows[b] - {rare[b]}) | {rare[a]}
    check(Counter(f for row in changed.values() for f in row) == frequency, "changed frequencies")
    check(all((rows[n] ^ changed[n]) <= set(rare.values()) for n in names), "changed recurring features")

    groups = sorted({q.groups[0] for q in probes if q.kind == "single"})
    sparse = {n: row.copy() for n, row in rows.items()}
    for group in groups:
        own = next(n for n in group if sum(n in g for g in groups) == 1)
        cues = {f for q in probes if q.kind == "single" and q.groups[0] == group for f in q.cues}
        sparse[own] = {min(cues & rows[own])}
    check(sum(len(row) == 1 for row in sparse.values()) == 6, "unexpected sparse members")
    return {"base": rows, "swap": changed, "one": sparse}, checks, probes, rare, groups


def _intervention(snapshot, names, rare):
    def question(n):
        return f"《{n}》有{rare[n]}吗？"
    report = explain_dual(snapshot, question(names[0]), intervene=True, control=question(names[-1]))
    trial = report["intervention"]
    check(trial["before"] == trial["restored"], "incomplete restoration")
    return {"margin_error": report["focus"]["error"], "spelling_error": report["spelling_focus"]["error"],
            "units": trial["units"], "restored": True,
            "target": [[trial[k]["target"]["fixed_margin"], trial[k]["target"]["answer"]["reason"]]
                       for k in ("before", "changed", "restored")],
            "control_stable": trial["before"]["control"] == trial["changed"]["control"]}


def measure(root, condition, seed, rows, checks, probes, rare, groups):
    report, snapshot = fit(root, seed, rows, checks=checks, corroborate=True, details=True)
    check(snapshot is not None, report)
    names = sorted(rows)
    queries = [q.text() for q in probes]
    queries.extend(f"《{name}》有哪些特点？" for name in names)
    # Same two questions in every condition, even when the observation has gone.
    for i, n in enumerate(names):
        for f in (rare[n], rare[names[i ^ 1]]):
            queries.append(f"《{n}》有{f}吗？")
    answers = cold_answers(snapshot, queries, details=True)
    model = load_dual(snapshot)
    for text, answer in zip(queries, answers):
        trace = {}
        check(model.answer(text, trace=trace) == answer and trace["stop"] == answer["reason"], "reload mismatch")
    stop = len(probes)
    general = answers[:stop]
    known = answers[stop:stop + len(names)]
    details = answers[stop + len(names):]
    stats, errors = scores(probes, general)
    counts = Counter()
    for i, (n, answer) in enumerate(zip(names, known)):
        detail = answer["findings"][0]
        exact = (set(detail["present"]) == rows[n] and set(detail["absent"]) == checks.get(n, set()))
        counts.update(profiles=1, profiles_exact=int(exact))
        expected = sorted(tuple(m for m in group if m != n) for group in groups if n in group)
        actual = sorted(map(tuple, answer.get("learned_groups", [])))
        counts["learned_groups_exact"] += actual == expected
        if len(rows[n]) == 1:
            counts.update(one=1, one_exact=int(exact), one_group_exact=int(actual == expected),
                          one_group_wrong=int(bool(actual) and actual != expected),
                          one_annotated=int(bool(actual) and answer.get("single_cue") in rows[n]))
        for j, f in enumerate((rare[n], rare[names[i ^ 1]])):
            want = "observed" if f in rows[n] else "unmeasured"
            counts[want] += 1
            counts[want + "_exact"] += details[2 * i + j]["reason"] == want
    report.update(cold=len(answers), known=counts, results=stats, errors=errors)
    if condition == "base":
        report["intervention"] = _intervention(snapshot, names, rare)
    return report, (general, known, details)


def sparse_controls(inputs, checks):
    """Replace the one retained clue by a universal or a misleading observation."""
    one = inputs["one"]
    common, = set.intersection(*inputs["base"].values())
    targets = sorted(n for n in one if len(one[n]) == 1)
    alternate = next(order for order in permutations(targets)
                     if all(n != other and not one[other].intersection(checks.get(n, set()))
                            for n, other in zip(targets, order)))
    return {"one": one, "common": {**one, **{n: {common} for n in targets}},
            "misleading": {**one, **{n: one[other] for n, other in zip(targets, alternate)}}}


def compare(seed, private, triple, *, replication=False):
    inputs, checks, probes, rare, groups = variants(seed, private, triple)
    if replication:
        inputs = sparse_controls(inputs, checks)
    reports, answers = {}, {}
    for condition, rows in inputs.items():
        with tempfile.TemporaryDirectory() as tmp:
            reports[condition], answers[condition] = measure(
                Path(tmp), condition, seed, rows, checks, probes, rare, groups)
    if replication:
        return {"seed": seed, "paired": {}, **reports}
    g, known, before = answers["base"]
    h, changed, after = answers["swap"]
    pair = Counter()
    for i, name in enumerate(sorted(rare)):
        if inputs["base"][name] == inputs["swap"][name]:
            pair["unrelated"] += 1
            pair["unrelated_stable"] += known[i] == changed[i]
        else:
            pair["swapped"] += 1
            pair["both_flipped"] += [a["reason"] for a in
                                     (before[2*i], before[2*i+1], after[2*i], after[2*i+1])] == [
                                         "observed", "unmeasured", "unmeasured", "observed"]
    pair.update(probes=len(g), probes_stable=sum(a == b for a, b in zip(g, h)))
    return {"seed": seed, "paired": pair, **reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("smoke", "confirm", "replication"), default="smoke")
    args = parser.parse_args()
    torch.set_num_threads(1)
    totals, paired = {}, Counter()
    suites = {"smoke": [(3201, 8, False)], "confirm": CONFIRM, "replication": REPLICATION}
    for spec in suites[args.suite]:
        study = compare(*spec, replication=args.suite == "replication")
        print(json.dumps(study, allow_nan=False), flush=True)
        paired.update(study["paired"])
        for k in sorted(study.keys() - {"seed", "paired"}):
            summary = totals.setdefault(k, {"known": Counter(), "results": defaultdict(Counter), "cold": 0})
            summary["known"].update(study[k]["known"])
            summary["cold"] += study[k]["cold"]
            for kind, stats in study[k]["results"].items():
                summary["results"][kind].update(stats)
    print(json.dumps({"suite": args.suite, "summary": totals, "paired": paired}, allow_nan=False))


if __name__ == "__main__":
    main()
