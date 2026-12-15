"""Evaluate blind outcome learning on CrossWOZ. Reads only official, local archives."""
import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import zipfile

import torch

from brain.interaction import Trial, agree, anticipate_batch, assess, predict_controls
from brain.meaning import fit_associations
from brain.meaning_feedback import MIN_MARGIN, novelty_cutoff
from brain.meaning_signal import expression
from .interaction_behavior import get_encoder


REVISION = "df82c9fdff91b9b130f2d6b89110d3870ba6260e"
BLOBS = {"train": "57eb9cbd004a2e59f301f9e1bdc5500ddf2a98ef",
         "val": "6de13a813f308802dab90d851132a17bc5064a73",
         "test": "5408e20adcc61347533b5ab1fa9ca4e65f269743"}
DAYS = 27


def load(directory, split):
    path = directory / (split + ".json.zip")
    data = path.read_bytes()
    if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != BLOBS[split]:
        raise ValueError("Unexpected archive. Check the pinned CrossWOZ revision.")
    with zipfile.ZipFile(path) as archive:
        result = extract(json.loads(archive.read(split + ".json")))
    result["sha256"] = hashlib.sha256(data).hexdigest()
    return result


def actions(turn, types):
    return {domain + "/" + slot.split("-")[0] for kind, domain, slot, _ in turn["dialog_act"] if kind in types}


def single(turn):
    requests = actions(turn, {"Request"})
    if turn["role"] != "usr" or len(requests) != 1:
        return None
    try:
        return expression(turn["content"]), next(iter(requests))
    except ValueError:
        return None


def extract(archive):
    """The prior annotation is needed to construct the failure cohort, not as a label.

    Outcome means a single requested slot was subsequently returned by the human
    service partner. It does not assert satisfaction or equivalence of the turns.
    """
    counts = Counter(dialogues=len(archive), adjacent=0, same=0, repairs=0, retained=0)
    cases, examples = [], []
    for dialog_id, dialog in archive.items():
        messages = dialog["messages"]
        day = int(hashlib.sha256(dialog_id.encode()).hexdigest()[:8], 16) % DAYS
        for i, turn in enumerate(messages):
            first = single(turn)
            if not first:
                continue
            cases.append(first)
            if i + 3 >= len(messages):
                continue
            response, next_turn, final = messages[i + 1:i + 4]
            following = single(next_turn)
            if response["role"] != "sys" or not following or final["role"] != "sys":
                continue
            text, prior = first
            outcome = following[1]
            counts["adjacent"] += 1
            counts["same"] += prior == outcome
            answered = {"Inform", "Recommend"}
            if prior in actions(response, answered) or outcome not in actions(final, answered):
                continue
            counts["repairs"] += 1
            counts["retained"] += prior == outcome
            examples.append((day, dialog_id, i, text, outcome, prior, following[0]))
    truth, events, responses = {}, [], []
    for n, (day, _, _, text, outcome, prior, following_text) in enumerate(sorted(examples), start=1):
        events.append(Trial(n, day, text, outcome))
        if text != following_text:
            responses.append(Trial(n, day, following_text, outcome))
        truth[n] = prior
    return {"counts": dict(counts), "events": tuple(events), "responses": tuple(responses),
            "cases": cases, "truth": truth}


def encoded(encoder, train, held):
    terms = list(dict.fromkeys(t.text for t in (*train["events"], *train["responses"])))
    vectors = dict(zip(terms, encoder.encode(terms)))
    unseen = list(dict.fromkeys(t for t, _ in held["cases"] if t not in vectors))
    vectors.update(zip(unseen, encoder.encode(unseen)))
    return vectors


def stream(events, vectors, *, resolved=False):
    """Only older simulated dates are available when fixing a new prediction."""
    observed = []
    for day in range(DAYS):
        prefix = assess(observed, day).history
        today = [t for t in events if t.day == day]
        if not prefix or not today:
            observed.extend(today)
            continue
        keys = torch.stack([vectors[t.text] for t in prefix])
        predictor = predict_controls if resolved else anticipate_batch
        predictions = predictor(prefix, keys, torch.stack([vectors[t.text] for t in today]))
        for row, parent in zip(today, predictions):
            observed.append(replace(row, parent=parent.number if parent else None))
    return assess(observed, DAYS)


def fit(examples, pairs, vectors):
    if not examples:
        return None
    names = sorted({label for _, _, label in examples})
    keys = torch.stack([vectors[t] for _, t, _ in examples])
    labels = torch.tensor([names.index(label) for _, _, label in examples])
    differences = (torch.stack([vectors[t] for _, a, b in pairs for t in (a, b)]).reshape(len(pairs), 2, -1)
                   if pairs else None)
    head = fit_associations(keys, labels, max(len(names), 2), differences)
    return head, names, novelty_cutoff(head, labels)


def score(model, cases, matrix, *, decisions=None):
    if model is None:
        if decisions is not None:
            decisions.extend([None] * len(cases))
        return {"n": len(cases), "known": 0, "top1": 0, "correct": 0, "wrong": 0,
                "abstain": len(cases), "cutoff": None}
    head, names, cutoff = model
    top, index = head.scores(matrix).sort(dim=-1, descending=True, stable=True)
    target = torch.tensor([names.index(label) if label in names else -1 for _, label in cases])
    valid = index[:, 0] < len(names)
    correct = (target == index[:, 0]) & valid
    show = valid & (top[:, 0] >= cutoff) & (top[:, 0] - top[:, 1] >= MIN_MARGIN)
    if decisions is not None:
        decisions.extend(names[n] if allow else None for n, allow in zip(index[:, 0].tolist(), show.tolist()))
    return {"n": len(cases), "known": int((target >= 0).sum()), "top1": int(correct.sum()),
            "correct": int((correct & show).sum()), "wrong": int((~correct & show).sum()),
            "abstain": int((~show).sum()), "cutoff": cutoff}


def verified(checked, truth):
    rows = [r for group in checked.groups for r in group]
    return {"groups": len(checked.groups), "outcomes": len(rows),
            "hits": len(checked.hits), "misses": len(checked.misses),
            "valid_outcomes": sum(r.outcome == truth[r.number] for r in rows),
            "pairs": len(checked.pairs()), "valid_links": sum(truth[r.number] == truth[p.number]
                                                             for r, p in checked.links()),
            "suspended": [checked.balance(g) for g in checked.suspended], "labels": len(checked.examples())}


def combined(left, right, vectors, cases, matrix, *, pairs=True, strict=False, recheck=False):
    choices = []
    forecasts = []
    for resolved, view in enumerate((left, right)):
        decisions = []
        controls = resolved and not strict
        if controls:
            rows = [(r.number, r.text, r.outcome) for r in view.rows]
            model = fit(rows, [], vectors) if view.controls() else None
        else:
            model = fit(view.examples(), view.pairs() if pairs else [], vectors)
        score(model, cases, matrix, decisions=decisions)
        if controls:
            eligible = view.controls()
            decisions = [action if action in eligible else None for action in decisions]
        if recheck and not resolved and model:
            keys = torch.stack([vectors[t.text] for t in view.rows])
            broad = predict_controls(view.rows, keys, matrix)
            decisions = [action if trial and action == trial.outcome else None
                         for action, trial in zip(decisions, broad)]
        choices.append(decisions)
        if view.history:
            keys = torch.stack([vectors[t.text] for t in view.history])
            predictor = predict_controls if controls else anticipate_batch
            suggestions = predictor(view.history, keys, matrix)
            forecasts.append([r.outcome if r else None for r in suggestions])
        else:
            forecasts.append([None] * len(cases))
    results = [agree(*row) for row in zip(*choices, *forecasts)]
    correct = sum(y == result for (_, y), result in zip(cases, results))
    abstain = results.count(None)
    return {"n": len(cases), "correct": correct, "wrong": len(cases) - correct - abstain,
            "abstain": abstain}


def evaluate(train, held, vectors):
    events, responses = train["events"], train["responses"]
    seen = {t.text for t in (*events, *responses)}
    cases = [(t, y) for t, y in held["cases"] if t not in seen]
    matrix = torch.stack([vectors[t] for t, _ in cases])
    active = stream(events, vectors)
    strict = stream(responses, vectors)
    resolved = stream(responses, vectors, resolved=True)
    examples, pairs = active.examples(), active.pairs()
    raw = [(r.number, r.text, r.outcome) for r in events]
    models = {"trust_all": fit(raw, [], vectors), "anchors": fit(examples, [], vectors),
              "paired": fit(examples, pairs, vectors),
              "trust_responses": fit([(r.number, r.text, r.outcome) for r in responses], [], vectors),
              "response_anchors": fit(strict.examples(), [], vectors),
              "response_paired": fit(strict.examples(), strict.pairs(), vectors)}
    shuffled, rechecked = [], []
    for seed in (19, 53, 71, 109, 131):
        outcomes = [r.outcome for r in events]
        random.Random(seed).shuffle(outcomes)
        labels = {r.number: y for r, y in zip(events, outcomes)}
        mixed = [stream([replace(t, outcome=labels[t.number]) for t in rows], vectors, resolved=use_actions)
                 for use_actions, rows in enumerate((events, responses))]
        shuffled.append(combined(*mixed, vectors, cases, matrix))
        rechecked.append(combined(*mixed, vectors, cases, matrix, recheck=True))
    report = {name: score(model, cases, matrix) for name, model in models.items()}
    report["shuffled"] = shuffled
    report["without_pairs"] = combined(active, resolved, vectors, cases, matrix, pairs=False)
    report["strict"] = combined(active, strict, vectors, cases, matrix, strict=True)
    report["response_forecasts"] = {"admitted": len(resolved.controls()), "hits": len(resolved.hits),
                                    "misses": len(resolved.misses), "n": len(responses)}
    report["consensus"] = combined(active, resolved, vectors, cases, matrix)
    # Preserve the original frozen scores even when reporting a later method.
    report["rechecked"] = {
        "consensus": combined(active, resolved, vectors, cases, matrix, recheck=True),
        "without_pairs": combined(active, resolved, vectors, cases, matrix, pairs=False, recheck=True),
        "shuffled": rechecked,
    }
    failed = [(r.text, held["truth"][r.number]) for r in held["events"] if r.text not in seen]
    if failed:
        subset = torch.stack([vectors[t] for t, _ in failed])
        report["earlier_unresolved"] = combined(active, resolved, vectors, failed, subset)
        report["rechecked"]["earlier_unresolved"] = combined(active, resolved, vectors, failed, subset, recheck=True)
    report["overlap"] = len(held["cases"]) - len(cases)
    most = Counter(r.outcome for r in events).most_common(1)
    report["prior"] = sum(y == most[0][0] for _, y in cases) if most else 0
    # Training first-request labels are used only for the following retrospective audit.
    report["verified"] = verified(active, train["truth"])
    report["strict_groups"] = len(strict.groups)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    torch.set_num_threads(1)
    encoder = get_encoder(args.model_dir, args.device)
    train = load(args.directory, "train")
    held = load(args.directory, args.split)
    result = evaluate(train, held, encoded(encoder, train, held))
    result.update(encoder=encoder.signature, revision=REVISION, split=args.split,
                  hashes=[train["sha256"], held["sha256"]], train=train["counts"], held=held["counts"])
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
