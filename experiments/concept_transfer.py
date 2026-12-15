"""Anonymous, held-out combinations. All subjects and probes are synthetic and local."""
from collections import Counter
import json
from pathlib import Path
import random
import tempfile

import torch

from brain.encounters import EVENTS
from brain.explanation import explain
from brain.live_session import LearningSession
from brain.live_weights import LiveWeights
from brain.weights import load_weights


LABELS = ("游戏", "电影", "书", "饮料", "食物")


def check(ok, detail):
    if not ok:
        raise AssertionError(detail)


def learn(path, lines):
    reply = LearningSession(LiveWeights(path, "synthetic")).handle("。".join(lines))
    check(reply["event"] == "learned", reply)


def detached(path):
    """Evaluation receives a separate file without history, examples or labels on the side."""
    copy = path.parent.parent / "eval" / path.name
    copy.parent.mkdir(exist_ok=True)
    copy.write_bytes(path.read_bytes())
    return copy


def materials(rng, size):
    # All identifiers come from one pool. Each of six pairs is split 3:3 among
    # six works. Neither the pair nor the queried work is ever in the fit.
    ids = iter(str(i) for i in rng.sample(range(10000000, 99999999), 1000))
    shared = next(ids)
    profiles, groups, pairs = {}, [], []
    for _ in range(size):
        core = [next(ids), next(ids)]
        members = [next(ids) for _ in range(6)]
        groups.append(sorted(members))
        for name in members:
            profiles[name] = {shared, *core, next(ids)}
        tests = []
        for _ in range(6):
            a, b = next(ids), next(ids)
            left = rng.sample(members, 3)
            for name in members:
                profiles[name].add(a if name in left else b)
            tests.append((next(ids), a, b))
        pairs.append(tests)
    cases = []
    for i, family in enumerate(pairs):
        for j, (name, a, b) in enumerate(family):
            other = pairs[(i + 1) % size][j][2]
            check(name not in profiles and not any({a, b} <= row for row in profiles.values()), name)
            cases.append((i, name, a, b, other))
    check(Counter(b for _, _, _, b, _ in cases) == Counter(c for _, _, _, _, c in cases), "unbalanced")
    rng.shuffle(cases)
    return profiles, groups, cases


def shuffled(rng, profiles):
    # Swap edges, keeping the exact feature frequencies and each object's length.
    rows = {k: v.copy() for k, v in profiles.items()}
    for _ in range(100 * len(rows)):
        a, b = rng.sample(list(rows), 2)
        left, right = sorted(rows[a] - rows[b]), sorted(rows[b] - rows[a])
        if left and right:
            x, y = rng.choice(left), rng.choice(right)
            rows[a].remove(x)
            rows[a].add(y)
            rows[b].remove(y)
            rows[b].add(x)
    def counts(data):
        return Counter(f for row in data.values() for f in row)
    check(counts(rows) == counts(profiles) and rows != profiles, "shuffle")
    return rows


def train(path, rng, profiles, *, checks=None):
    lines = []
    for data, marker in ((profiles, "的"), (checks or {}, "确认不支持")):
        for name, features in data.items():
            parts = sorted(features)
            rng.shuffle(parts)
            for start in range(0, len(parts), 16):
                lines.append(f"我测试了《{name}》{marker}{'、'.join(parts[start:start + 16])}")
    rng.shuffle(lines)
    learn(path, [*lines, "我的昵称是晨风"])
    model = load_weights(detached(path))
    check(model.read(EVENTS) == [(line, True) for line in lines], "inexact event recall")
    return model


def probe(name, *features):
    return f"《{name}》有{'、'.join(features)}，可能属于哪一类？"


def score(model, groups, cases, labels=None):
    hits = rejected = crossed = single = noisy = sparse = conflict = old_mean = 0
    for i, name, a, b, other in cases:
        def correct(answer):
            items = answer["findings"]
            return (len(items) == 1 and items[0]["peers"] == groups[i]
                    and items[0]["category"] == (labels[i] if labels else ""))

        result = model.answer(probe(name, a, b))
        hits += correct(result)
        rejected += result["kind"] == "unknown"
        crossed += model.answer(probe(name, a, other))["kind"] == "unknown"
        single += sum(model.answer(probe(name, f))["kind"] == "unknown" for f in (a, b))
        conflict += model.answer(probe(name, a, b, other))["kind"] == "unknown"
        sparse += model.answer(probe(name, a, b, "Z", "Y"))["kind"] == "unknown"
        trace = {}
        if correct(model.answer(probe(name, a, b, "Z"), concept_trace=trace)):
            noisy += 1
            # The initial score counted unseen features as zero. For these two
            # known features plus one novel one, that gate is strictly stronger.
            hit, = [s for s in trace["targets"][name]["scores"] if s["matched"]]
            old_mean += 2 * hit["sum_counts"] >= 3 * len(groups[i])
    return {"pairs": len(cases), "exact": hits, "refused": rejected,
            "cross_rejected": crossed, "single_rejected": single, "conflict_rejected": conflict,
            "sparse_rejected": sparse, "extra_unseen_exact": noisy, "old_mean_extra_exact": old_mean}


def naming(path, groups, labels):
    learn(path, [f"我喜欢的{label}是{name}" for members, label in zip(groups, labels)
                 for name in members[:2]])
    return load_weights(detached(path))


def intervention(path, positive, negative):
    snapshot = path.read_bytes()
    yes = explain(path, positive, intervene=True, control="我的昵称是什么？")
    no = explain(path, negative)
    trial = yes["intervention"]
    check(yes["answer"]["kind"] == "answer" and no["answer"]["kind"] == "unknown", "pair")
    check(path.read_bytes() == snapshot and trial["before"] == trial["restored"], "restore")
    check(yes["focus"]["key"] == EVENTS and yes["sources"]["history"] == "unavailable", "origin")
    def point(row):
        return [round(row["fixed_margin"], 6), row["answer"]["kind"]]
    return {"positive": positive, "negative": negative, "units": len(trial["units"]),
            "pair": [yes["focus"]["first"], yes["focus"]["second"]],
            "errors": [r["focus"]["error"] for r in (yes, no)],
            "target": [point(trial[t]["target"]) for t in ("before", "changed", "restored")],
            "control": [point(trial[t]["control"]) for t in ("before", "changed", "restored")]}


def preference_controls(root, named, cases):
    _, name, a, b, _ = next(c for c in cases if c[0] == 0)
    _, _, x, y, _ = next(c for c in cases if c[0] == 1)
    results = {}
    for condition, verb, features in (("plain", "", (a, b)), ("play", "玩", (a, b)),
                                      ("other_group", "玩", (x, y)), ("no_evidence", "玩", ())):
        path = root / condition
        path.write_bytes(named.read_bytes())
        lines = [f"我喜欢{verb}{name}", "我喜欢玩沙子", "我喜欢苹果"]
        if features:
            lines.append(f"我测试了《{name}》的{'、'.join(features)}")
        learn(path, lines)
        model = load_weights(detached(path))
        def values(text):
            return [item["value"] for item in model.answer(text)["findings"]]
        check(name in values("我喜欢什么"), "lost preference")
        direct = values("我喜欢玩什么游戏")
        games = values("我喜欢的作品里，哪些可能是游戏")
        films = values("我喜欢的作品里，哪些可能是电影")
        check(games == ([name] if condition in {"plain", "play"} else []), games)
        check(films == ([name] if condition == "other_group" else []), films)
        check((name in direct) == bool(verb) and "沙子" in direct and "苹果" not in direct, direct)
        results[condition] = {"direct": name in direct, "game": name in games, "film": name in films,
                              "sand_direct": "沙子" in direct}
    return results


def overlap_controls(path, rng, profiles, groups, cases):
    """A shared feature and a shared pair are distinct challenges. Report both."""
    results = []
    for extra in ({"X"}, {"X", "Y"}):
        overlap = {name: row | extra if name in groups[0] + groups[1] else row
                   for name, row in profiles.items()}
        model = train(path.with_name(f"overlap-{len(extra)}"), rng, overlap)
        found = model.answer("我测试过的作品可以怎么分组？")["findings"]
        exact = refused = 0
        for i, name, a, b, _ in cases:
            reply = model.answer(probe(name, a, b))
            exact += [f["peers"] for f in reply["findings"]] == [groups[i]]
            refused += reply["kind"] == "unknown"
        partition = sorted(f["peers"] for f in found) == sorted(groups)
        results.append({"shared": len(extra), "groups": len(found), "partition_exact": partition,
                        "exact": exact, "refused": refused})
    return results


def study(root, seed, size):
    rng = random.Random(seed)
    profiles, groups, cases = materials(rng, size)
    path = root / "train" / "anonymous"
    original = train(path, rng, profiles)
    found = original.answer("我测试过的作品可以怎么分组？")["findings"]
    check(sorted(item["peers"] for item in found) == sorted(groups) and
          not any(item["category"] for item in found), "initial unlabeled grouping")
    anonymous = score(original, groups, cases)
    null = score(train(path.with_name("shuffled"), rng, shuffled(rng, profiles)), groups, cases)
    # Keep the exact same names, questions and features but give every collection
    # of experiences to the next cohort. Require the entire peer set to follow.
    moved = groups[1:] + groups[:1]
    changed = {dest: profiles[src] for old, new in zip(groups, moved) for src, dest in zip(old, new)}
    reassigned = score(train(path.with_name("moved"), rng, changed), moved, cases)
    _, name, a, b, other = cases[0]
    causal = intervention(detached(path), probe(name, a, b), probe(name, a, other))
    labels = LABELS[:size]
    named = path.with_name("named")
    mapped = path.with_name("changed")
    named.write_bytes(path.read_bytes())
    mapped.write_bytes(path.read_bytes())
    assigned = score(naming(named, groups, labels), groups, cases, labels)
    shifted = labels[1:] + labels[:1]
    renamed = score(naming(mapped, groups, shifted), groups, cases, shifted)
    arms = preference_controls(path.parent, named, cases)
    overlap = overlap_controls(path, rng, profiles, groups, cases)
    n = len(cases)
    passed = (null["refused"] == n and overlap[0]["partition_exact"] and overlap[0]["exact"] == n
              and all(s["exact"] == s["cross_rejected"] == s["extra_unseen_exact"] ==
                      s["conflict_rejected"] == s["sparse_rejected"] == n and s["single_rejected"] == 2 * n
                      for s in (anonymous, assigned, renamed, reassigned)))
    return {"seed": seed, "format": original.format, "objects": len(profiles), "groups": len(found),
            "anonymous": anonymous, "shuffled": null, "moved": reassigned, "named": assigned, "renamed": renamed,
            "preferences": arms, "intervention": causal, "controlled_checks": passed,
            "overlap": overlap, "two_shared_features": overlap[1]["partition_exact"] and overlap[1]["exact"] == n}


def main():
    torch.set_num_threads(1)
    passed = True
    for seed, size in ((33, 3), (1212, 5), (82391, 4)):
        with tempfile.TemporaryDirectory() as directory:
            report = study(Path(directory), seed, size)
        print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)
        passed &= report["controlled_checks"]
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
