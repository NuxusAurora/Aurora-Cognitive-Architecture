"""Synthetic paired capacity controls and cue ablation. No persistent state or network."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import random
import tempfile
from unittest.mock import patch

import torch

from brain.content import PagedMemory
from brain.content_training import fit_fields
from brain.encounters import PERSON
from brain.learning import _partition, recover
from brain.live_session import LearningSession
from brain.live_weights import LiveWeights
from brain.preferences import QUALIFIERS
from brain.routines import LIVE_KEYS
from brain.weights import export_weights, load_weights
from .portable_capacity import synthetic


def require(ok, detail):
    if not ok:
        raise AssertionError(detail)


def density(root, count, seed):
    expected = {key: [] for key in LIVE_KEYS}
    if count == 180:
        expected["我们", "经历"] = [(f"我们一起完成了第{i:03}轮记忆测试", True) for i in range(1, count + 1)]
    else:
        expected.update(synthetic(count, seed)[0])
    # Reconstruct the v2 control with the same widths, budget and raw-target boundaries.
    pages = []
    for fields in _partition(expected, dense=False):
        model, report = fit_fields(fields, 180)
        require(all(report["checks"].values()), report)
        pages.append(model)
    path = root / f"control-{count}.safetensors"
    export_weights(PagedMemory(pages), path)
    before = path.read_bytes()
    require(recover(load_weights(path)) == expected, "v2")
    chat = LearningSession(LiveWeights(path, "synthetic"))
    answer = chat.handle("/压缩")
    require(answer["event"] == "compacted", answer)
    moved = root / f"cold-{count}.safetensors"
    moved.write_bytes(path.read_bytes())
    after = load_weights(moved)
    require(recover(after) == {**expected, QUALIFIERS: []}, "v3")
    require(chat.handle("/撤销")["event"] == "undone" and path.read_bytes() == before, "undo")
    return {"count": count, "v2_pages": len(pages), "v3_pages": len(after.pages),
            "v2_bytes": len(before), "v3_bytes": moved.stat().st_size,
            "raw": answer["raw_symbols"], "encoded": answer["encoded_symbols"], "exact": True}


def associations(root, seed):
    rng = random.Random(seed)
    names = [f"阿{v}" for v in rng.sample(range(1000, 9999), 12)]
    places = [f"湖{v}" for v in rng.sample(range(1000, 9999), 6)]
    titles = [f"星{v}" for v in rng.sample(range(1000, 9999), 5)]
    reports = []
    path = root / "learner.safetensors"
    updated = LearningSession(LiveWeights(path, "synthetic"))
    for day in range(1, 7):
        batch = []
        for i, name in enumerate(names):
            place = places[(i + (day == 6)) % len(places)]
            title = titles[(i + (day == 5)) % len(titles)]
            line = f"2026-06-{day:02}我和{name}在{place}玩了《{title}》"
            batch.append(line)
            reports.append((name, place, "玩" + title, line))
        reply = updated.handle("。".join(batch))
        require(reply["event"] == "learned", reply)
    moved = root / "reader.safetensors"
    moved.write_bytes(path.read_bytes())
    model = load_weights(moved)
    require(model.read(("用户", "经历")) == [(r[-1], True) for r in reports], "timeline")
    # The reference below comes from generated roles, not from the admission parser.
    direct, shared, unknown = 0, 0, 0
    for name in names:
        for question, index in ((f"我和{name}去过哪里？", 1), (f"我和{name}做过什么？", 2)):
            items = model.answer(question)["findings"]
            expected = {r[index] for r in reports if r[0] == name}
            require({f["value"] for f in items} == expected and len(items) == len(expected), question)
            for item in items:
                require(item["evidence"] == [r[-1] for r in reports if r[0] == name and r[index] == item["value"]],
                        "direct evidence")
            direct += 1
        require(model.answer(f"我和陌生{name}去过哪里？")["kind"] == "unknown", "unseen")
        unknown += 1
    for a, b in combinations(names, 2):
        question = f"{a}和{b}有什么共同点？"
        actual = model.answer(question)["findings"]
        expected = {}
        for index, relation in ((1, "地点"), (2, "活动")):
            for value in {r[index] for r in reports if r[0] == a} & {r[index] for r in reports if r[0] == b}:
                expected[relation, value] = [next(r[-1] for r in reports if r[0] == who and r[index] == value)
                                              for who in (a, b)]
        require({(f["relation"], f["value"]): f["evidence"] for f in actual} == expected, question)
        if expected:
            shared += 1
        else:
            unknown += 1
    # Disable only the person cue channel. Content and place/activity cues remain intact.
    original = type(model.pages[0]).predict
    def blocked(page, key):
        return (None, 0.0) if key[0] == PERSON else original(page, key)
    with patch.object(type(model.pages[0]), "predict", blocked):
        require(model.read(("用户", "经历")) == [(r[-1], True) for r in reports], "ablation changed content")
        require(all(model.answer(f"我和{name}去过哪里？")["kind"] == "unknown" for name in names), "cue leak")
    return {"reports": len(reports), "direct_exact": direct, "shared_exact": shared, "unknown_exact": unknown,
            "person_cues_blocked": len(names), "content_retained": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("density", "links", "all"), default="all")
    parser.add_argument("--seed", type=int, default=33)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        if args.mode != "density":
            print(json.dumps(associations(root, args.seed)), flush=True)
        if args.mode != "links":
            for count in (180, 480, 660):
                print(json.dumps(density(root, count, args.seed)), flush=True)


if __name__ == "__main__":
    main()
