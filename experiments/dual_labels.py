"""Matched label budgets on old panels and an independent MONK's holdout."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import tempfile
from zipfile import ZipFile

import torch
from torch.nn import functional as F

from brain.dual_weights import THRESHOLD, load_dual
from .concept_transfer import check
from .evidence_labels import FLAGS, ZOO, labelled_readouts, panel, representations
from .experience_learning import fit


# J. Wnek, MONK's Problems (1993), UCI, CC BY 4.0. https://doi.org/10.24432/C5R30R
MONKS = ("e501ada3b21d876ab86f3e1614747bd2edc443a685f229a25e480aa1dea629f6",
         "945650affde377c27f6218c8b17893e339ea831f4bee9f9d7123020699cfbf40",
         "1d816ae7347afaf895050667adc3f382904c6ed2332d0a2d09353f5e6cb54612")


def monks(path):
    """Combine the published truth tables by attribute tuple, before a new fixed split."""
    tables = []
    with ZipFile(path) as archive:
        for i, digest in enumerate(MONKS, 1):
            with archive.open(f"monks-{i}.test") as source:
                raw = source.read(16384)
            check(sha256(raw).hexdigest() == digest, f"unexpected MONK {i} table")
            table = {tuple(r[1:7]): int(r[0]) for r in map(str.split, raw.decode("ascii").splitlines())}
            check(len(table) == 432 and (not tables or table.keys() == tables[0].keys()), "unpaired tuples")
            tables.append(table)
    order = sorted(tables[0])
    random.Random(88971).shuffle(order)
    ids = iter(map(str, random.Random(88972).sample(range(10000000, 99999999), 1000)))
    codes, rows, labels, folds = {}, {}, {}, {}
    for i, values in enumerate(order):
        name = next(ids)
        for pair in enumerate(values):
            if pair not in codes:
                codes[pair] = next(ids)
        rows[name] = {codes[pair] for pair in enumerate(values)}
        folds[name] = int(i < 108)
        labels[name] = {str(j) for j, table in enumerate(tables, 1) if table[values]}
    return rows, folds, labels


@torch.no_grad()
def dual_vectors(model, train, held):
    """Use parameters for training rows. Held queries supply their own cues, never their labels."""
    observed = model.detail.read()
    check(observed is not None and observed.names == list(train), "missing training titles")
    check(observed.profiles(1) == train and not observed.profiles(-1), "inexact training recall")
    check(not set(held).intersection(observed.names), "held title in memory")
    train_x = (observed.scores > THRESHOLD).float()
    held_x = torch.tensor([[f in row for f in observed.terms] for row in held.values()], dtype=torch.float32)
    full = torch.cat([train_x, held_x])
    vectors = representations(model.general, train, held)
    counts = train_x.sum(0)
    check(torch.equal(vectors["attributes"], full[:, counts >= 2]), "repeated attributes changed")
    # Give the entire general block the norm of one active binary attribute.
    # The existing probe applies the same final row normalization to every arm.
    general = F.normalize(vectors["membership"], dim=1)
    vectors["rare"] = torch.cat([general, full[:, 10 * counts <= len(train)]], dim=1)
    vectors["details"] = full
    vectors["dual"] = torch.cat([general, full], dim=1)
    return vectors


def measure(root, index, rows, folds, labels):
    train = {n: rows[n] for n in sorted(rows) if folds[n] != index}
    held = {n: rows[n] for n in sorted(rows) if folds[n] == index}
    check(not any(r in train.values() for r in held.values()), "profile leakage")
    report, snapshot = fit(root, 9320 + index, train, checks={}, corroborate=True, details=True)
    check(snapshot is not None, report)
    original = snapshot.read_bytes()
    model = load_dual(snapshot)
    before = {key: t.clone() for key, t in model.state_dict().items()}
    vectors = dual_vectors(model, train, held)
    results = labelled_readouts(index, train, held, labels, vectors)
    check(original == snapshot.read_bytes() and all(t.equal(before[k]) for k, t in model.state_dict().items()),
          "the label probe changed the memory")
    return {**report, **results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="原始 zoo.data、flag.data 或 UCI MONK's Problems 压缩包")
    args = parser.parse_args()
    if args.file.suffix.lower() == ".zip":
        dataset, material, indices = "monks", monks(args.file), [0]
    else:
        raw = args.file.read_bytes()
        dataset = {ZOO: "zoo", FLAGS: "flags"}.get(sha256(raw).hexdigest())
        if not dataset:
            parser.error("数据与指定的 Zoo 或 Flags 摘要不符。")
        material = panel([r.split(",") for r in raw.decode("ascii").splitlines()], dataset)
        indices = sorted(set(material[1].values()))
    torch.set_num_threads(1)
    totals = defaultdict(lambda: defaultdict(Counter))
    for index in indices:
        with tempfile.TemporaryDirectory() as tmp:
            report = measure(Path(tmp), index, *material)
        print(json.dumps({"dataset": dataset, **report}, allow_nan=False), flush=True)
        for budget, results in report["results"].items():
            for name, stats in results.items():
                totals[budget][name].update(stats)
    print(json.dumps({"dataset": dataset, "summary": totals}, allow_nan=False))


if __name__ == "__main__":
    main()
