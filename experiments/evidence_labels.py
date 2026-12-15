"""Labelled readouts of a frozen dictionary. Never used to answer memory queries."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import tempfile

import torch
from torch.nn import functional as F

from brain.evidence_weights import load_evidence
from .concept_transfer import check
from .evidence_external import material
from .evidence_flags import _DIGEST as FLAGS, flags
from .experience_external import _DIGEST as ZOO
from .experience_learning import fit


def panel(records, dataset):
    if dataset == "zoo":
        rows, labels, folds, _ = material(records, multiple=True)
    else:
        rows, _, folds = flags(records)
        # Counts of bars, stripes and suns/stars are absent from the inputs.
        labels = {n: {key for j, key in ((7, "bars"), (8, "stripes"), (22, "sunstars")) if int(row[j])}
                  for n, row in zip(rows, records)}
    return rows, folds, labels


@torch.no_grad()
def representations(model, train, held):
    """Use training vocabulary only. Average independent cue activations per work."""
    frequencies = Counter(f for row in train.values() for f in row)
    features = sorted(f for f in frequencies if frequencies[f] >= 2)
    slots, valid = model.lookup(features)
    check(valid.all() and slots.unique().numel() == len(features), "unreliable representation")
    output = model(slots)
    x = torch.tensor([[f in row for f in features] for row in [*train.values(), *held.values()]],
                     dtype=torch.float32)
    frequency = x.sum(1, keepdim=True).clamp_min(1)
    return {"attributes": x, "routing": x @ output.hidden / frequency,
            "membership": x @ output.membership / frequency}


def predict(train, labels, held):
    """Select every active label. No constraint on the number of labels per item."""
    vocabulary = sorted(set().union(*labels))
    if not vocabulary:
        return [set() for _ in held]
    targets = torch.tensor([[k in item for k in vocabulary] for item in labels], dtype=torch.float32)
    x, query = (F.normalize(block, dim=1) for block in (train, held))
    weights = torch.nn.Parameter(torch.zeros((len(vocabulary), x.shape[1])))
    bias = torch.nn.Parameter(torch.zeros(len(vocabulary)))
    opt = torch.optim.Adam([weights, bias], lr=.1)
    for _ in range(250):
        logits = F.linear(x, weights, bias)
        loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="sum") + .05 * weights.square().sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        logits = F.linear(query, weights, bias)
        check(torch.isfinite(logits).all(), "non-finite label scores")
        return [{k for k, v in zip(vocabulary, row) if v > 0} for row in logits.tolist()]


def counts(expected, predicted):
    check(len(expected) == len(predicted), "missing held-out rows")
    out = Counter()
    for want, found in zip(expected, predicted):
        out.update(total=1, exact=int(want == found), multiple=int(len(want) > 1),
                   multiple_exact=int(len(want) > 1 and want == found), proposed_multiple=int(len(found) > 1),
                   empty_true=int(not want), empty_predicted=int(not found),
                   added=len(found - want), omitted=len(want - found))
    return out


def evaluate(vectors, examples, known, test):
    """Baselines use exactly the same training labels, including the nearest neighbour."""
    seen = vectors["attributes"][examples]
    query = vectors["attributes"][test:]
    common = query @ seen.T
    union = query.sum(1, keepdim=True) + seen.sum(1) - common
    nearest = (common / union.clamp_min(1)).argmax(1)
    freq = Counter(k for item in known for k in item)
    majority = {k for k in freq if 2 * freq[k] > len(known)}
    results = {"majority": [majority] * len(query), "nearest": [known[i] for i in nearest.tolist()]}
    for key, x in vectors.items():
        results[key] = predict(x[examples], known, x[test:])
    return results


def labelled_readouts(index, train, held, labels, vectors):
    train_labels = [labels[n] for n in train]
    targets = [labels[n] for n in held]
    order = list(range(len(train)))
    random.Random(70311 + index).shuffle(order)
    results, predictions = {}, {}
    for fraction in ("quarter", "full"):
        selected = order[:len(train) // 4] if fraction == "quarter" else order
        known = [train_labels[i] for i in selected]
        found = evaluate(vectors, selected, known, len(train))
        shuffled = known.copy()
        random.Random(75311 + index).shuffle(shuffled)
        for name in ("membership", "dual"):
            if name in vectors:
                x = vectors[name]
                found["shuffled_" + name] = predict(x[selected], shuffled, x[len(train):])
        results[fraction] = {key: counts(targets, values) for key, values in found.items()}
        predictions[fraction] = {"examples": len(selected),
                                 "predictions": {k: list(map(sorted, v)) for k, v in found.items()}}
    return {"fold": index, "results": results, "held": list(held),
            "targets": list(map(sorted, targets)), "readouts": predictions}


def measure(root, index, rows, folds, labels):
    train = {n: rows[n] for n in sorted(rows) if folds[n] != index}
    held = {n: rows[n] for n in sorted(rows) if folds[n] == index}
    check(not any(r in train.values() for r in held.values()), "profile leakage")
    report, snapshot = fit(root, 9320 + index, train, checks={}, corroborate=True)
    check(snapshot is not None, "no frozen dictionary")
    original = snapshot.read_bytes()
    model = load_evidence(snapshot)
    before = {key: t.clone() for key, t in model.state_dict().items()}
    results = labelled_readouts(index, train, held, labels, representations(model, train, held))
    check(snapshot.read_bytes() == original and
          all(t.equal(before[k]) for k, t in model.state_dict().items()), "updated the self-supervised model")
    return {**report, **results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="UCI Zoo 的 zoo.data 或 Flags 的 flag.data")
    args = parser.parse_args()
    raw = args.file.read_bytes()
    dataset = {ZOO: "zoo", FLAGS: "flags"}.get(sha256(raw).hexdigest())
    if not dataset:
        parser.error("数据与冻结的 Zoo 和 Flags 摘要均不符。")
    torch.set_num_threads(1)
    rows, folds, labels = panel([r.split(",") for r in raw.decode("ascii").splitlines()], dataset)
    totals = defaultdict(lambda: defaultdict(Counter))
    for index in sorted(set(folds.values())):
        with tempfile.TemporaryDirectory() as temp:
            report = measure(Path(temp), index, rows, folds, labels)
        print(json.dumps({"dataset": dataset, **report}, allow_nan=False), flush=True)
        for fraction, results in report["results"].items():
            for name, stats in results.items():
                totals[fraction][name].update(stats)
    print(json.dumps({"dataset": dataset, "summary": totals}, allow_nan=False))


if __name__ == "__main__":
    main()
