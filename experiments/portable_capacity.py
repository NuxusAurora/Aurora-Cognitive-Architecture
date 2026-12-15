"""Standalone capacity controls on synthetic records, never a user's memory."""
import argparse
import json
from pathlib import Path
import random
import string
import tempfile
import time

import torch

from brain.content_training import fit_fields
from brain.learning import learn, recover
from brain.live_session import LearningSession
from brain.live_weights import LiveWeights
from brain.observations import Edit
from brain.personal import PERSONAL_KEYS
from brain.preferences import DENSE_KEYS
from brain.weights import export_weights, load_weights


def synthetic(count, seed):
    rng = random.Random(seed)
    keys = [(actor, field) for field in ("经历", "喜欢") for actor in ("用户", "我们", "ACA")]
    fields = {key: [] for key in PERSONAL_KEYS}
    edits = []
    for i in range(count):
        key = keys[i % len(keys)]
        value = "".join(rng.choices(string.ascii_letters + string.digits, k=24))
        pair = (value, i % 5 != 3)
        fields[key].append(pair)
        edits.append(Edit(key, *pair))
    return fields, edits


def batch(count, seed, mode):
    fields, edits = synthetic(count, seed)
    start = time.monotonic()
    if mode == "pages":
        model, report = learn(None, edits)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "portable.safetensors"
            export_weights(model, path)
            model = load_weights(path)
    else:
        width = {"base": 192, "wide": 384}[mode]
        model, report = fit_fields(fields, 180, hidden_size=width)
    # Score complete fields, not per-byte accuracy. Also check untrained-for-content empty slots.
    results = {key: model.read(key) == fields.get(key, []) for key in model.keys}
    return {"mode": mode, "count": count, "seed": seed, "parameters": sum(p.numel() for p in model.parameters()),
            "pages": report.get("pages", 1), "steps": report["steps"],
            "exact_active": sum(results[k] for k, values in fields.items() if values),
            "active": sum(bool(v) for v in fields.values()),
            "empty_errors": sum(not ok for k, ok in results.items() if not fields.get(k)),
            "seconds": round(time.monotonic() - start, 2), "exact": all(results.values())}


def stream():
    """Each turn changes a preference and a nickname, and adds two ordered experiences."""
    expected = {key: [] for key in DENSE_KEYS}
    expected["用户", "习惯"] = [("睡前读书", True)]
    transfers = 0
    reused = 0
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "0.safetensors"
        chat = LearningSession(LiveWeights(path, "simulation"))
        for i in range(90):
            if i and i % 15 == 0:
                other = path.with_name(f"{i}.safetensors")
                other.write_bytes(path.read_bytes())
                path = other
                chat = LearningSession(LiveWeights(path, "simulation"))
                transfers += 1
            events = [f"我们一起完成了第{2*i+j:03}轮记忆测试" for j in (1, 2)]
            preference = "我喜欢围棋" if i % 2 == 0 else "我不喜欢围棋"
            turn = ["我习惯睡前读书"] if not i else []
            reply = chat.handle("。".join([*turn, *events, f"我的昵称是星{i}", preference]))
            expected["我们", "经历"].extend((value, True) for value in events)
            expected["用户", "昵称"] = [(f"星{i}", True)]
            expected["用户", "喜欢"] = [("围棋", i % 2 == 0)]
            actual = recover(load_weights(path))
            if reply["event"] != "learned" or any(actual.get(k, []) != v for k, v in expected.items()):
                raise AssertionError(f"turn {i+1} failed: {reply}")
            reused += reply["reused"]
            if (i + 1) % 15 == 0:
                print(json.dumps({"turns": i + 1, "events": len(expected["我们", "经历"]),
                                  "pages": reply["pages"], "transfers": transfers, "reused": reused,
                                  "bytes": path.stat().st_size, "seconds": round(time.monotonic() - start, 2),
                                  "exact": True}), flush=True)
        if list(Path(root).rglob("*.sqlite*")):
            raise AssertionError("unexpected ledger")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["base", "wide", "pages", "all", "stream"], default="all")
    parser.add_argument("--counts", nargs="+", type=int, choices=[60, 120, 180, 300, 480, 660, 900],
                        default=[300, 480, 660, 900])
    parser.add_argument("--seed", type=int, default=33)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.mode == "stream":
        stream()
        return
    for count in args.counts:
        for mode in (["base", "wide", "pages"] if args.mode == "all" else [args.mode]):
            result = batch(count, args.seed, mode)
            print(json.dumps(result), flush=True)
            if mode == "pages" and not result["exact"]:
                raise AssertionError("published model did not round-trip")


if __name__ == "__main__":
    main()
