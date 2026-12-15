"""Paired evidence, overlap and missing-observation studies using detached snapshots."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
import random
import tempfile

import torch

from brain.evidence_weights import load_evidence
from brain.experience_objective import NoStructure
from brain.experience_training import fit_experiences
from .concept_cold import cold_answers
from .concept_transfer import check, shuffled
from .evidence_audit import ablations, exact, interventions, known_groups, scores
from .evidence_cases import panel
from .experience_cases import thin
from .experience_learning import fit


_LAYOUTS = ((8, 1, False), (8, 2, False), (10, 3, False), (12, 4, False),
            (8, 1, True), (8, 2, True))
_REPLICATION = ((8, 2, False), (10, 2, False), (12, 3, False), (14, 3, False),
                (8, 1, True), (8, 2, True), (10, 2, True), (12, 3, True))
SUITES = {"smoke": [(3102, 8, 2, False)], "dev": [(3112, 8, 2, True), (3157, 12, 3, False)],
          "confirm": [(104101 + i, *layout) for i, layout in enumerate(_LAYOUTS * 2)],
          "stress": [(105301 + i, *layout) for i, layout in enumerate(_LAYOUTS)],
          "replication": [(117801 + i, *layout) for i, layout in enumerate(_REPLICATION)]}


def read(snapshot, probes):
    model = load_evidence(snapshot)
    answers = cold_answers(snapshot, [q.text() for q in probes], evidence=True)
    for q, answer in zip(probes, answers):
        trace = {}
        check(model.answer(q.text(), trace=trace) == answer and answer["reason"] == trace["stop"],
              "tracing or reloading changed an answer")
    return model, answers


def previous(rows, probes):
    """The old reader sees the identical positive records. Its stop is a diagnostic."""
    try:
        model, _ = fit_experiences(rows, refine=True)
    except NoStructure:
        return {"no_structure": 1}
    counts = Counter(published=1)
    for q in probes:
        trace = {}
        answer = model.answer(q.text().replace("哪几类", "哪一类"), trace=trace)
        path = answer["findings"][0]["path"] if answer["findings"] else []
        counts[q.kind + "_old_incompatible"] += trace["stop"] == "incompatible"
        if q.groups:
            counts[q.kind + "_old_exact"] += tuple(sorted(map(tuple, path))) == q.groups
    return counts


def measure(seed, rows, checks, probes, *, audit=False, corroborate=False):
    with tempfile.TemporaryDirectory() as tmp:
        report, snapshot = fit(Path(tmp), seed, rows, checks=checks, corroborate=corroborate)
        report["scheduled"] = Counter(q.kind for q in probes)
        if snapshot is None:
            return report, {}
        model, answers = read(snapshot, probes)
        results, first = scores(probes, answers)
        report.update(cold=len(answers), results=results, first_errors=first,
                      stops=Counter(a["reason"] for a in answers))
        if audit:
            report["known"] = known_groups(snapshot, model, probes)
            report["previous"] = previous(rows, probes)
            report["ablation"] = ablations(model, rows, checks, probes, answers)
            report["interventions"] = interventions(snapshot, probes)
        correct = {q.text(): exact(q, a) for q, a in zip(probes, answers)}
        check(len(correct) == len(probes), "duplicate question")
        return report, correct


def paired(seed, variants, *, corroborate=False):
    reports, good = {}, {}
    for key, (rows, checks, probes) in variants.items():
        reports[key], good[key] = measure(seed, rows, checks, probes, audit=key == "both",
                                          corroborate=corroborate)
        if key not in ("both", "move"):
            check(reports[key]["observations_sha256"] == reports["both"]["observations_sha256"],
                  "positive observations changed")
    joint = Counter()
    for q in variants["both"][2]:
        if q.kind == "single":
            joint["within"] += 1
            joint["within_all_three"] += all(good[k].get(q.text(), False)
                                              for k in ("both", "within", "disagreement"))
        if q.kind in ("multi", "triple", "conflict", "direct"):
            joint[q.kind] += 1
            joint[q.kind + "_all_three"] += all(good[k].get(q.text(), False)
                                                  for k in ("both", "one_way", "untested"))
    for condition in ("swap", "move"):
        if condition not in variants:
            continue
        for q in variants[condition][2]:
            kind = condition + "_" + q.kind
            joint[kind] += 1
            joint[kind + "_both"] += all(good[k].get(q.text(), False) for k in ("both", condition))
    return reports, joint


def stress(seed, variants, *, corroborate=False):
    rows, checks, probes = variants["both"]
    cases = [q for q in probes if q.kind in ("single", "multi", "triple", "conflict", "direct", "insufficient")]
    result = {}
    for rate in (0., 0.05, 0.1, 0.2):
        sample = {k: row for k, row in thin(rows, seed + 30000, rate).items() if row}
        report, _ = measure(seed, sample, checks, cases, corroborate=corroborate)
        report["lost_works"] = len(rows) - len(sample)
        report["lost_questions"] = sum(any(sum(f in row for row in sample.values()) < 2 for f in q.cues)
                                       for q in cases)
        result[str(rate)] = report
    # Preserve work lengths and cue counts but remove all explicit tests.
    noise = shuffled(random.Random(seed + 60000), rows)
    null = [replace(q, kind="shuffled", groups=()) for q in cases if q.groups]
    result["shuffled"], _ = measure(seed, noise, {}, null, corroborate=corroborate)
    return result, {}


def summarize(reports):
    totals = {}
    for report in reports:
        for condition, info in report.items():
            out = totals.setdefault(condition, {"status": Counter(), "cold": 0, "scheduled": Counter(),
                                                "results": defaultdict(Counter), "previous": Counter(),
                                                "ablation": Counter(), "stops": Counter(), "known": Counter()})
            out["status"][info["status"]] += 1
            out["cold"] += info.get("cold", 0)
            for key in ("scheduled", "previous", "ablation", "stops", "known"):
                out[key].update(info.get(key, {}))
            for name, row in info.get("results", {}).items():
                out["results"][name].update(row)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES, default="smoke")
    parser.add_argument("--corroborate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    reports, joint = [], Counter()
    study = stress if args.suite in {"stress", "replication"} else paired
    for i, (seed, size, shared, triple) in enumerate(SUITES[args.suite]):
        context = (5, 7)[i % 2] if args.suite == "replication" else 6
        variants = panel(seed, size, shared, triple=triple, context=context)
        report, pairs = study(seed, variants, corroborate=args.corroborate)
        reports.append(report)
        joint.update(pairs)
        print(json.dumps({"seed": seed, "triple": triple, "context": context, "suite": args.suite,
                          "corroborate": args.corroborate, "joint": pairs, **report},
                         allow_nan=False), flush=True)
    summary = summarize(reports)
    print(json.dumps({"suite": args.suite, "corroborate": args.corroborate, "summary": summary,
                      "joint": joint}, allow_nan=False))
    if any(s["status"]["unpublished"] for s in summary.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
