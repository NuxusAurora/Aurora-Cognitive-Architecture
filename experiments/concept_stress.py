"""Measure errors from incomplete profiles and from non-identifiable category boundaries."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import tempfile

import torch

from brain.concept_paths import resolve
from brain.concept_training import consolidate_concepts
from brain.concept_weights import load_concepts
from brain.hierarchy import hierarchy, paths_by_feature
from brain.weights import load_weights
from .concept_cases import REGRESSION, regression
from .concept_hierarchy import measured
from .concept_transfer import check, learn


def missing(seed, size, rate, repetitions=20, *, transfer_dir=None):
    """Thin the same observations under nested masks. Test questions remain unchanged."""
    profiles, tests, _ = regression(seed, size)
    result = Counter()
    transfer = {}
    for trial in range(repetitions):
        rng = random.Random(seed * 100 + trial)
        rows = {n: {f for f in sorted(row) if rng.random() >= rate} for n, row in profiles.items()}
        branches = hierarchy(rows)
        index = paths_by_feature(branches)
        if trial == 0 and transfer_dir is not None:
            # Never choose a mask by its outcome. Keep failures distinct from refusals.
            if not branches or not all(rows.values()):
                transfer = {"published": False, "reason": "no groups or empty work"}
            else:
                held = [q for q in tests if q.kind == "fine"]
                try:
                    report, _, _ = measured(transfer_dir, seed, rows, held)
                except ValueError as exc:
                    transfer = {"published": False, "reason": str(exc)}
                else:
                    transfer = {"published": True, "induction": report["induction"]["fine"],
                                "weights": report["weights"]["fine"], "agreement": report["path_agreement"]}
        result["no_groups"] += not branches
        for q in tests:
            if q.kind not in ("fine", "cross"):
                continue
            path = resolve({f: index.get(f, ()) for f in q.features})
            if q.kind == "fine":
                result["total"] += 1
                result["exact"] += path == q.path
                result["refused"] += not path
                result["wrong"] += bool(path) and path != q.path
                result["right_leaf_wrong_path"] += bool(path) and path != q.path and path[-1] == q.path[-1]
            else:
                result["cross"] += 1
                result["cross_accepted"] += bool(path)
    return {"seed": seed, "missing_rate": rate, "repeats": repetitions, **result,
            **({"first_mask": transfer} if transfer else {})}


def indistinguishable():
    # Identical observations can be consistent with either a useful superclass
    # or two unrelated kinds that happen to share a distribution channel.
    profiles = {str(i): set("XYAB" if i < 4 else "XYCD" if i < 8 else "EF") for i in range(12)}
    index = paths_by_feature(hierarchy(profiles))
    predicted = resolve({f: index[f] for f in "XY"})
    # With no stable internal contrast, just one broad group is justified.
    unstructured = {n: (row - set("ABCD")) | {"id" + n} for n, row in profiles.items()}
    without = hierarchy(unstructured)
    check(all(len(node.path) == 1 for node in without) and len(without) == 2, "invented split")
    return {"broad_prediction": predicted, "correct_if_common_category": predicted == (tuple("01234567"),),
            "correct_if_incidental": not predicted, "no_distinctive_features_depth": 1}


def paraphrase(root):
    path = root / "train" / "memory"
    rows = [f"我测试了《{title}》的存档、组队、{cue}" for title, cue in
            zip("甲乙丙丁", ("联机", "联机", "匹配", "匹配"))]
    rows += [f"我测试了《{title}》的字幕、配音" for title in "戊己庚"]
    learn(path, rows)
    memory = load_weights(path)
    snapshot = root / "eval" / "concepts"
    consolidate_concepts(path, snapshot)
    network = load_concepts(snapshot)
    results = {}
    for pair in ("联机、匹配", "联网、匹配", "联机、配对", "联网、配对"):
        q = f"《海岸》有{pair}，可能属于哪个大类和小类？"
        results[pair] = [model.answer(q)["kind"] for model in (memory, network)]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("dev", "check"), default="dev")
    args = parser.parse_args()
    torch.set_num_threads(1)
    suite = REGRESSION if args.suite == "dev" else [(66000 + i, 3 + i % 3) for i in range(12)]
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps({"suite": args.suite, "ambiguity": indistinguishable(),
                          "rewording": paraphrase(Path(tmp))}, ensure_ascii=False))
        for seed, size in suite:
            for rate in (0, 0.05, 0.1, 0.2):
                folder = Path(tmp) / str(seed) if rate == 0.2 else None
                print(json.dumps(missing(seed, size, rate, transfer_dir=folder), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
