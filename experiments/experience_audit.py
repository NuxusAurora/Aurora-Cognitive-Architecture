"""Scoring and parameter interventions only. Nothing here is imported by a trainer."""
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import torch

from brain.experience_explanation import explain_experiences
from .concept_hierarchy import observed
from .concept_transfer import check


def scores(cases, answers, stops=()):
    """Never let an accurate terminal set rescue a wrong path, or a failed fit count as a refusal."""
    check(len(cases) == len(answers) and (not stops or len(stops) == len(cases)), "incomplete answers")
    counts = defaultdict(Counter)
    for i, (q, answer) in enumerate(zip(cases, answers)):
        path = observed(answer)
        row = counts[q.kind]
        row["total"] += 1
        row["exact"] += path == q.path
        row["refused"] += not path
        row["wrong"] += bool(path) and path != q.path
        row["right_last_wrong_path"] += bool(q.path and path) and path[-1] == q.path[-1] and path != q.path
        if stops:
            row["critic_rejected"] += stops[i] == "incompatible"
    return dict(counts)


def first_error(cases, answers):
    """Keep the first wrong *answer* reproducible, separately from missed positives."""
    for q, answer in zip(cases, answers):
        path = observed(answer)
        if path and path != q.path:
            return {"kind": q.kind, "question": q.text(), "expected": q.path, "observed": path}
    return None


def baselines(rows, cases):
    """Only the evaluator sees the previous statistical method and the correct answers."""
    from brain.concept_paths import resolve
    from brain.hierarchy import hierarchy, paths_by_feature
    index = paths_by_feature(hierarchy(rows))
    result = defaultdict(Counter)
    for q in cases:
        path = resolve({f: index.get(f, ()) for f in q.features})
        row = result[q.kind]
        row["total"] += 1
        row["statistical_exact"] += path == q.path
        row["statistical_refused"] += not path
        if q.path:
            union = tuple(sorted(n for n, features in rows.items() if features.intersection(q.features)))
            row["union_last_exact"] += union == q.path[-1]
    return dict(result)


@torch.no_grad()
def analytic_heads(original):
    """Optima of the two logistic losses, conditional on the *learned* dictionary."""
    other = deepcopy(original)
    p = original.decoder.double().sigmoid()
    mean = p.mean(1, keepdim=True)
    both = p @ p.T / p.shape[1]
    log_joint = both.clamp_min(1e-12).log()
    other.predictor.copy_(log_joint - (mean - both).clamp_min(1e-12).log())
    other.critic.copy_(log_joint - (mean @ mean.T).clamp_min(1e-12).log())
    return other


def _pair(snapshot, positive, negative, other):
    initial = Path(snapshot).read_bytes()
    yes = explain_experiences(snapshot, positive.text(), intervene=True, control=other.text())
    no = explain_experiences(snapshot, negative.text())
    check(Path(snapshot).read_bytes() == initial, "file changed")
    trial = yes["intervention"]
    check(trial["before"] == trial["restored"], "restore")

    def series(which):
        return [[trial[phase][which]["fixed_margin"], trial[phase][which]["answer"]["kind"]]
                for phase in ("before", "changed", "restored")]

    return {"questions": [q.text() for q in (positive, negative, other)],
            "stops": [r["decision"]["stop"] for r in (yes, no)],
            "errors": [r["focus"]["error"] for r in (yes, no)],
            "projection_errors": [item[key]["error"] for item in yes["projections"]
                                  for key in ("implication", "membership")],
            "target": series("target"), "control": series("control"), "units": trial["units"],
            "control_preserved": trial["before"]["control"]["answer"] == trial["changed"]["control"]["answer"]}


@torch.no_grad()
def ablations(snapshot, original, cases, answers):
    held = [q for q in cases if q.kind in ("fine", "gap_fine") and len(q.path) > 1]
    negatives = [q for q in cases if q.kind == "sibling"]
    names = original.names()
    shuffled = dict(zip(names, names[1:] + names[:1]))
    model = deepcopy(original)
    model.decoder[:, [names.index(shuffled[n]) for n in names]] = original.decoder
    moved = [observed(model.answer(q.text())) for q in held]
    model.decoder.zero_()
    cleared = sum(model.answer(q.text())["kind"] == "unknown" for q in held)
    check(model.names() == names, "spelling changed")
    model.decoder.copy_(original.decoder)
    model.predictor.copy_(original.predictor.T)
    reverse = [observed(model.answer(q.text())) for q in held]
    model.predictor.copy_(original.predictor)
    # Remove the learned veto without touching the latent units or directional head.
    model.critic.fill_(1.)
    bypass = [observed(model.answer(q.text())) for q in negatives]
    previous = {q.name: q.path for q in held}
    check(model.names() == names, "spelling changed")
    result = {"held": len(held), "siblings": len(negatives), "cleared_refused": cleared,
              "moved_exact": sum(p == q.moved(shuffled).path for q, p in zip(held, moved)),
              "moved_original": sum(p == q.path for q, p in zip(held, moved)),
              "reversed_exact": sum(p == q.path for q, p in zip(held, reverse)),
              "reversed_last_only": sum(p == q.path[-1:] for q, p in zip(held, reverse)),
              "bypass_parent": sum(p == previous[q.name][:1] for q, p in zip(negatives, bypass)),
              "bypass_refused": sum(not p for p in bypass)}
    # Always use the first eligible probe, without searching for a successful intervention.
    if held and negatives:
        q = held[0]
        other = next(c for c in held if c.path[0] != q.path[0])
        result["trace"] = _pair(snapshot, q, negatives[0], other)
    check([original.answer(q.text()) for q in cases] == answers, "intervention escaped the copy")
    return result
