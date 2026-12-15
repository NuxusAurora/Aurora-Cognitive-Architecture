"""Strict set scoring and parameter controls. Never imported by a training process."""
from collections import Counter, defaultdict
from copy import deepcopy

import torch

from brain.evidence_explanation import explain_evidence
from brain.evidence_objective import absence_matrix
from brain.experience_training import _observations
from .concept_transfer import check


def groups(answer):
    found = tuple(sorted(tuple(sorted(f["peers"])) for f in answer["findings"]))
    check(bool(found) == (answer["kind"] == "answer"), "inconsistent answer")
    return found


def exact(q, answer):
    return answer["evidence_state"] == q.state and groups(answer) == q.groups


def scores(probes, answers):
    check(len(probes) == len(answers), "missing answers")
    result = defaultdict(Counter)
    first = {}
    for q, answer in zip(probes, answers):
        state, found = answer["evidence_state"], groups(answer)
        row = result[q.kind]
        row["total"] += 1
        row[state] += 1
        if q.kind == "shuffled":
            # Chance co-occurrences are real in the shuffled data. There is no
            # gold relationship, only the rate at which groups are proposed.
            row["assigned"] += bool(found)
            continue
        row["state_correct"] += state == q.state
        row["exact"] += exact(q, answer)
        row["wrong_groups"] += bool(found) and found != q.groups
        row["missed_groups"] += bool(q.groups) and not found
        row["false_exclusive"] += state == "exclusive" and q.state != "exclusive"
        row["accepted_conflict"] += bool(found) and q.state == "exclusive"
        if not exact(q, answer):
            first.setdefault(q.kind, {"question": q.text(), "expected": [q.state, q.groups],
                                      "observed": [state, found], "reason": answer["reason"]})
    return dict(result), first


def known_groups(snapshot, model, probes):
    """Separate readout of training titles, with the target itself removed."""
    from .concept_cold import cold_answers
    names = model.names()
    groups_seen = {q.groups[0] for q in probes if q.kind == "single"}
    questions = [f"《{n}》可能属于哪几类？" for n in names]
    answers = cold_answers(snapshot, questions, evidence=True)
    result = Counter()
    for title, question, answer in zip(names, questions, answers):
        check(model.answer(question) == answer, "membership reload")
        expected = tuple(sorted(tuple(n for n in g if n != title) for g in groups_seen if title in g))
        key = f"groups_{len(expected)}"
        result[key] += 1
        result[key + "_exact"] += groups(answer) == expected
        result[key + "_wrong"] += bool(groups(answer)) and groups(answer) != expected
    return result


@torch.no_grad()
def analytic(model, rows, checks):
    """Optima of the logistic losses given the quantized learned work activations."""
    names, cues, x = _observations(rows)
    missing = absence_matrix(rows, checks, names, cues)
    other = deepcopy(model)
    p = model.decoder.sigmoid()
    activity = torch.cat((x, p))
    pos, neg = activity @ x.T, activity @ missing.T
    shared = p @ p.T
    other.witness.copy_(pos[:len(x)] / (1 + pos[:len(x)]))
    other.shared.copy_(shared / (1 + shared))
    other.counter.copy_(neg / (1 + neg + pos))
    return other


@torch.no_grad()
def ablations(model, rows, checks, probes, answers):
    result = Counter()
    known = [q for q in probes if q.kind in {"multi", "triple"}]
    outside = [q for q in probes if q.kind == "conflict"]
    direct = [q for q in probes if q.kind == "direct"]
    result.update(multiple=len(known), transfer=len(outside), direct=len(direct), all=len(probes))
    other = analytic(model, rows, checks)
    result["analytic_agree"] = sum(other.answer(q.text()) == a for q, a in zip(probes, answers))
    other = deepcopy(model)
    other.counter[len(model.address):].zero_()
    result["transfer_without_context"] = sum(exact(q, other.answer(q.text())) for q in outside)
    result["direct_without_context"] = sum(exact(q, other.answer(q.text())) for q in direct)
    other.shared.zero_()
    result["multiple_without_context"] = sum(exact(q, other.answer(q.text())) for q in known)
    other = deepcopy(model)
    other.counter.zero_()
    result["transfer_without_checks"] = sum(exact(q, other.answer(q.text())) for q in outside)
    result["direct_without_checks"] = sum(exact(q, other.answer(q.text())) for q in direct)
    other = deepcopy(model)
    names = model.names()
    mapping = dict(zip(names, names[1:] + names[:1]))
    other.decoder.copy_(model.decoder.roll(1, dims=1))
    for q in known:
        moved = tuple(sorted(tuple(sorted(mapping[n] for n in g)) for g in q.groups))
        result["follows_columns"] += groups(other.answer(q.text())) == moved
    other.decoder.zero_()
    result["cleared_refused"] = sum(not groups(other.answer(q.text())) for q in known)
    check([model.answer(q.text()) for q in probes] == answers, "ablation changed the published model")
    return result


def interventions(snapshot, probes):
    """Fix targets and control before inspecting any scores, including any abstention."""
    result = {}
    control = next(q for q in reversed(probes) if q.kind == "single")
    for kind in ("multi", "conflict", "direct"):
        q = next(q for q in probes if q.kind == kind)
        report = explain_evidence(snapshot, q.text())
        row = result[kind] = {"question": q.text(), "control_question": control.text(),
                              "stop": report["decision"]["stop"]}
        if "focus" not in report:
            continue
        focus = report["focus"]
        row.update(head=focus["head"], error=focus["error"],
                   projection_error=max((p["membership"]["error"] for p in report.get("projections", [])),
                                        default=0.))
        if focus["first"] == 0:
            continue
        trial = explain_evidence(snapshot, q.text(), intervene=True, control=control.text())["intervention"]
        check(trial["before"] == trial["restored"], "incomplete restoration")
        row.update(units=trial["units"], restored=True)
        for key in ("target", "control"):
            row[key] = [[trial[step][key]["fixed_margin"], trial[step][key]["answer"]["reason"]]
                        for step in ("before", "changed", "restored")]
            row[key + "_changed"] = trial["before"][key]["answer"] != trial["changed"][key]["answer"]
    return result
