"""Diagnostic only. Compare free exploration and one unresolved exception on the same Zoo case."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import tempfile

import torch

from brain.explanation import explain
from brain.weights import load_weights
from .active_memory import _cli, _isolated, _learn
from .concept_transfer import check, train
from .dual_platypus import PAIR, zoo_observations


def demo(root, data):
    rows, checks = zoo_observations(data)
    target = "鸭嘴兽"
    # Same Boolean measurements as the anonymous benchmark. No leg counts, classes or predictions.
    rows = {n: {f for f in row if not f.startswith("腿数")} for n, row in rows.items()}
    yes, no = rows[target], checks[target]
    check({"产卵", "哺乳"} <= yes and len(yes | no) == 15, "source changed")
    rows[target], checks[target] = {"哺乳"}, set()
    memory = root / "train" / "memory"
    baseline = train(memory, random.Random(24301), rows, checks=checks)
    check(baseline.answer(PAIR)["reason"] == "unmeasured", "hidden fact leaked into training")
    original = memory.read_bytes()
    reference = _learn(root / "train-reference" / "memory",
                       f"我观察到《{target}》有{'、'.join(sorted(yes))}。我观察到《{target}》没有{'、'.join(sorted(no))}")
    path = _isolated(root / "reviewed", reference)
    args = ("explore", "--reviewed", path, "--source", "Zoo-复查", "--budget", "3")
    report = {"question": PAIR, "before": baseline.answer(PAIR)["reason"], "format": baseline.format}
    for mode, focus in (("open", ()), ("goal", ("--question", PAIR))):
        working = _isolated(root / mode, original)
        acquired = _cli(working, *args, *focus)
        model = load_weights(_isolated(root / f"{mode}-read", working.read_bytes()))
        actual = model.answer(PAIR)
        steps = acquired["steps"]
        selected = {step["feature"] for step in steps}
        check(len(selected) == acquired["acquired"] == len(steps) and 0 < len(steps) <= 3, "unexpected cost")
        for step in steps:
            feature = step["feature"]
            expected = "observed" if feature in yes else "checked_absent"
            check(step["target"] == target and step["recheck"] == step["outcome"] == expected, step)
            fact, = explain(working, step["question"])["sources"]["facts"]
            check(fact["revision"]["reference_sha256"] == sha256(reference).hexdigest(), "missing origin")
        for term in (yes | no) - selected - {"哺乳"}:
            check(model.answer(f"《{target}》有{term}吗？")["reason"] == "unmeasured", "unasked fact leaked")
        if mode == "goal":
            check(selected == {"产卵"} and actual == acquired["goal"]["result"]
                  and actual["reason"] == "observed" and acquired["stop"] == "settled", "goal mismatch")
        report[mode] = {"steps": [{"feature": s["feature"], "outcome": s["outcome"],
                                   "prediction": s["basis"].get("prediction"),
                                   "reduction_bits": s.get("reduction_bits")} for s in steps],
                        "after": actual["reason"], "stop": acquired["stop"]}
        _cli(working, "chat", "--learn", "--offline", "--jsonl", lines=("/撤销", "/退出"))
        check(working.read_bytes() == original and path.read_bytes() == reference, "failed to restore")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="UCI Zoo 原始 zoo.data")
    options = parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as directory:
        print(json.dumps(demo(Path(directory), options.file.read_bytes()), ensure_ascii=False, allow_nan=False))
