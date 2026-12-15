"""Optional, offline transfer measurement on the original UCI Zoo data file."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import tempfile

import torch

from brain.concept_symbols import MIN_CONFIDENCE
from brain.experience_weights import MIN_SCORE
from .concept_cases import Case
from .concept_hierarchy import observed
from .concept_transfer import check
from .experience_learning import fit, read


# R. Forsyth, Zoo (1990), UCI, CC BY 4.0. https://doi.org/10.24432/C5R59V
_DIGEST = "cddc71c26ab9bc82795b8f4ff114cade41885d92720c6af29ffb69bcf73f0315"


def split(records):
    """Assign identical profiles and duplicate names to a single fold, without looking at type."""
    rows, labels, folds, names, legs = {}, {}, {}, {}, set()
    ids = iter(map(str, random.Random(1441).sample(range(10000000, 99999999), 1000)))
    codes = {}
    blocks = []
    for name, *values, label in records:
        title = next(ids)
        cues = set()
        for i, value in enumerate(values):
            if i != 12 and value == "0":
                continue
            key = (i, value)
            if key not in codes:
                codes[key] = next(ids)
            cues.add(codes[key])
            if i == 12:
                legs.add(codes[key])
        rows[title], labels[title], names[title] = cues, label, name
        group = {title}
        for other in list(blocks):
            if any(name == names[t] or cues == rows[t] for t in other):
                group.update(other)
                blocks.remove(other)
        blocks.append(group)
    rng = random.Random(7091)
    rng.shuffle(blocks)
    for i, block in enumerate(blocks):
        folds.update({t: i % 5 for t in block})
    return rows, labels, folds, legs


def _auc(scores, members):
    wins = [(1 if scores[a] > scores[b] else 0.5 if scores[a] == scores[b] else 0)
            for a in members for b in scores if b not in members]
    return sum(wins) / len(wins)


@torch.inference_mode()
def _ranking(model, features, rows, expected):
    # Diagnostic only. These scores never override an answer or supply a cutoff.
    slots, known = model.lookup(sorted(features))
    names = model.names()
    pred = model(slots[known]).membership[slots[known]]
    values = pred.mean(0).tolist() if len(pred) else [0.] * len(names)
    raw = {k: len(v & features) / len(v | features) for k, v in rows.items()}
    return _auc(dict(zip(names, values)), expected), _auc(raw, expected)


@torch.inference_mode()
def veto_audit(model, training, animals):
    """Post hoc checks on refused profiles. No alternative answer replaces a primary score."""
    other = deepcopy(model)
    other.critic.fill_(1.)
    counts = Counter()
    for q in animals:
        trace = {}
        model.answer(q.text(), trace=trace)
        if trace["stop"] != "incompatible":
            continue
        features = trace["features"]
        blocked = [(p["left"], p["right"]) for p in trace["pairs"] if p["score"] <= MIN_SCORE]
        counts["coobserved_veto"] += any(
            any(features[a] in row and features[b] in row for row in training.values()) for a, b in blocked)
        counts["reliable_veto"] += any(
            max(trace["background"][a], trace["background"][b]) <= 1 - MIN_CONFIDENCE for a, b in blocked)
        skipped = {}
        other.answer(q.text(), trace=skipped)
        counts["bypass_" + skipped["stop"]] += 1
    return counts


def study(root, index, rows, labels, folds, legs, *, refine=False):
    training = {n: v for n, v in rows.items() if folds[n] != index}
    held = {n: v for n, v in rows.items() if folds[n] == index}
    check(not any(v in training.values() for v in held.values()), "profile leakage")
    report, snapshot = fit(root, 9100 + index, training, refine=refine)
    report.update(fold=index, scheduled=len(held))
    if snapshot is None:
        return report
    questions = [Case("animal", n, tuple(sorted(features))) for n, features in held.items()]
    familiar = [f for f in sorted(legs) if sum(f in row for row in training.values()) >= 2]
    questions.extend(Case("exclusive", "新作", pair) for pair in combinations(familiar, 2))
    model, answers, stops = read(snapshot, questions)

    # Type labels enter the scoring step only. There is no external hierarchy.
    counts = Counter()
    for q, answer, stop in zip(questions, answers, stops):
        path = observed(answer)
        if q.kind == "exclusive":
            counts["exclusive"] += 1
            counts["exclusive_refused"] += not path
            counts["exclusive_critic"] += stop == "incompatible"
            continue
        expected = {n for n in training if labels[n] == labels[q.name]}
        counts["tested"] += 1
        counts["exact"] += bool(path) and set(path[-1]) == expected
        counts["wrong"] += bool(path) and set(path[-1]) != expected
        counts["refused"] += not path
        counts["critic_refused"] += stop == "incompatible"
        if 0 < len(expected) < len(training):
            predicted, jaccard = _ranking(model, held[q.name], training, expected)
            counts["ranked"] += 1
            counts["neural_auc_sum"] += predicted
            counts["jaccard_auc_sum"] += jaccard
    counts.update(veto_audit(model, training, questions[:len(held)]))
    report.update(results=counts, stops=Counter(stops[:len(held)]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="解压后的 UCI Zoo 原版 zoo.data")
    parser.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    raw = args.file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _DIGEST:
        parser.error("zoo.data 与冻结的数据摘要不符。")
    torch.set_num_threads(1)
    panel = split([line.split(",") for line in raw.decode("ascii").splitlines()])
    totals, status = Counter(), Counter()
    for index in range(5):
        with tempfile.TemporaryDirectory() as tmp:
            report = study(Path(tmp), index, *panel, refine=args.refine)
        print(json.dumps(report, allow_nan=False), flush=True)
        status[report["status"]] += 1
        totals.update(report.get("results", {}))
    summary = {"status": status, "scheduled": len(panel[0]), "refine": args.refine, **totals}
    if totals["ranked"]:
        for method in ("neural", "jaccard"):
            summary[method + "_auc"] = totals[method + "_auc_sum"] / totals["ranked"]
    print(json.dumps({"summary": summary}, allow_nan=False))
    if status["unpublished"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
