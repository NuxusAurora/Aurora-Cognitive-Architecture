"""Run the six v0.1 experiments against the installed, frozen pretrained model."""
import argparse
from contextlib import closing
from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time

import torch

from brain.backbone import FrozenBackbone
from brain.binding import BindingReadout
from brain.checkpoints import Checkpoints
from brain.console import configure_output
from brain.consolidation import consolidate, replay_groups
from brain.cortex import RECIPES, evaluate_head, evaluate_update, validation_set, without_values
from brain.fast_weights import FAST_METHODS
from brain.hippocampus import strength
from brain.runtime import open_brain, parameter_answer


# These final prompts are separate from training prompts and promotion probes.
# The aliases and codes are arbitrary, so pretraining alone cannot supply the bindings.
FIRST = [
    ("云舟站的代号是青榆九号。", "能告诉我云舟站用的代号吗？", "青榆九号"),
    ("灯塔站的代号是焰石四号。", "我想知道灯塔站用的代号。", "焰石四号"),
    ("阿岚喜欢雾港棋。", "阿岚最偏爱哪一款游戏？", "雾港棋"),
    ("雾港棋属于琥珀策略类。", "雾港棋归入哪一类别？", "琥珀策略类"),
]
SECOND = [
    ("镜湖站的代号是沙砾五号。", "镜湖站用什么代号来标识？", "沙砾五号"),
    ("栖木站的代号是流光二号。", "有人问起栖木站的代号，该怎么答？", "流光二号"),
]


def check(condition, detail):
    if not condition:
        raise AssertionError(json.dumps(detail, ensure_ascii=False, default=str))


def score(encoder, head, cases):
    queries = [q for _, q, _ in cases]
    predictions = head.classify(encoder.encode(queries), texts=queries)
    actual = [[label for label, _ in row] for row in predictions]
    return {"correct": sum(row == [(case[2], True)] for row, case in zip(actual, cases)),
            "total": len(cases), "answers": [[value for value, _ in row] for row in actual]}


def put_batch(fast, batch, group):
    for i, (text, _, _) in enumerate(batch):
        fast.remember(text, source=f"experiment/{group}/{i+1}")


def fast_experiments(encoder, state, method=None):
    result = {}
    now = 1_800_000_000.0
    with open_brain(state, encoder, clock=lambda: now) as (fast, _):
        if method:
            fast.ledger.configure_fast(method)
        q = "我喜欢什么游戏？"
        check(fast.ask(q)["kind"] == "unknown", "pre-write control")
        start = time.perf_counter()
        first = fast.remember("我喜欢星际争霸。", source="interview/1")
        answer = fast.ask(q)
        latency = round(1000 * (time.perf_counter()-start), 1)
        item, = answer["findings"]
        check(item["value"] == "星际争霸" and item["sources"] == [first] and
              answer["evidence"][0]["source"] == "interview/1", answer)
        result["1_realtime"] = {"before": "unknown", "after": item["value"],
                                "source": answer["evidence"][0]["source"], "write_plus_read_ms": latency}
        genre = fast.remember("用户喜欢即时战略游戏。", source="interview/2")
        both = fast.ask("用户可能喜欢什么类型的游戏？")["findings"]
        check(any(f["kind"] == "reported_fact" and f["sources"] == [genre] for f in both), both)
        check(any(f["kind"] == "inference" and f["sources"] == [first, genre]
                  and f["rule"] == "co_preference" for f in both), both)
        member = fast.remember("星际争霸属于即时战略游戏。", source="review/game-catalog",
                               origin="reviewed")
        joined = fast.ask("用户可能喜欢什么类型的游戏？")["findings"]
        check(any(f.get("rule") == "preference_and_membership" and f["sources"] == [first, member]
                  for f in joined), joined)
        result["2_association"] = {"direct": [genre], "co_preference": [first, genre],
                                   "membership_inference": [first, member]}
        old = fast.remember("我喜欢游戏 A。", source="interview/old", occurred=now-100)
        new = fast.remember("我不喜欢游戏 A。", source="interview/new", occurred=now-10)
        change = fast.ask("我还喜欢游戏 A 吗？")
        fact, = change["findings"]
        check(not fact["positive"] and fact["sources"] == [new] and fact["supersedes"] == [old], change)
        result["4_conflict"] = {"current": "不喜欢", "current_id": new, "previous_id": old,
                                "sources": [e["source"] for e in change["evidence"]]}
    with open_brain(state.parent/"decay", encoder, clock=lambda: now) as (fast, _):
        if method:
            fast.ledger.configure_fast(method)
        i = fast.remember("我喜欢星际争霸。", source="ablation")
        s0 = strength(fast.ledger.factors(now)[0], now)
        check(fast.ask("我喜欢什么游戏？")["kind"] == "answer", "pre-ablation")
        row = fast.ledger.factors(now)[0]
        s1, later = strength(row, now), strength(row, now+30*86400)
        fast.weaken(i, 0.0)
        check(s1 > s0 and later < s1 and fast.ask("我喜欢什么游戏？")["kind"] == "unknown"
              and fast.ledger.watermark() == 1, "ablation with intact event")
        result["fast_weight_control"] = {"after_ablation": "unknown", "intact_episodes": 1,
                                         "write_strength": s0, "after_use": s1, "after_30_days": later}
        cue = "窗外响起了钟声。"
        loud = fast.remember(cue, source="ranking/A", importance=1)
        quiet = fast.remember(cue, source="ranking/B", importance=0.4)
        order = [e["id"] for e in fast.recall(cue, 2)]
        fast.weaken(loud, 0.25)
        changed = [e["id"] for e in fast.recall(cue, 2)]
        check(order == [loud, quiet] and changed == [quiet, loud], [order, changed])
        result["fast_weight_control"].update(order_before=order, order_after=changed)
    return result


def train_experiments(encoder, state, recipe=None, method=None):
    with open_brain(state, encoder) as (fast, versions):
        if method:
            fast.ledger.configure_fast(method)
        put_batch(fast, FIRST, "A")
        a = consolidate(encoder, fast.ledger, versions, recipe=recipe)
        check(a["status"] == "promoted", a)
        first = versions.load()
        blank = without_values(first.head)
        zero = score(encoder, blank, FIRST)
        heldout = score(encoder, first.head, FIRST)
        check(zero["correct"] == 0 and heldout["correct"] == heldout["total"], [zero, heldout])
        inferred = parameter_answer(encoder, versions, "阿岚平时最爱玩什么？", then="类别")
        check(any(f["via"] == "雾港棋" and f["value"] == "琥珀策略类"
                  for f in inferred["findings"]), inferred)
        consolidation = {"same_vocabulary_zero_weights": zero["correct"], "heldout": heldout,
                         "untrained_composition": inferred["findings"], "v1": a["metrics"]}

        put_batch(fast, SECOND, "B")
        b = consolidate(encoder, fast.ledger, versions)
        check(b["status"] == "promoted", b)
        latest = versions.load()
        old, fresh = score(encoder, latest.head, FIRST), score(encoder, latest.head, SECOND)
        check(old["correct"] == old["total"] and fresh["correct"] == fresh["total"], [old, fresh])

        # Deterministic negative control on a disposable candidate: exchange two
        # label readouts, then run the *production* retention and promotion gates.
        bad = deepcopy(latest.head)
        groups = replay_groups(fast.ledger.history(), latest.source_ids)
        validation = validation_set(encoder, groups, latest.source_ids)
        before = evaluate_head(bad, validation)
        language_before = encoder.language_loss()
        i, j = [bad.labels.index((value, True)) for value in ("青榆九号", "焰石四号")]
        with torch.no_grad():
            if isinstance(bad, BindingReadout):
                bad.bindings[:, :, [i, j]] = bad.bindings[:, :, [j, i]].clone()
            else:
                bad.weight[[i, j]] = bad.weight[[j, i]].clone()
                bad.bias[[i, j]] = bad.bias[[j, i]].clone()
        assessment = evaluate_update(encoder, latest.head, bad, validation, before, language_before,
                                     initial=latest.head.state_dict())
        check(not assessment["checks"]["retention"], assessment)
        rejected = versions.publish(latest, bad, latest.lineage, {**assessment, "control": "swapped_readouts"})
        check(versions.load().version == latest.version, "rejected candidate became active")
        versions.rollback(first.version)
        restored = score(encoder, versions.load().head, FIRST)
        check(restored == heldout, "rollback changed predictions")
        versions.rollback(latest.version)
        retention = {"old_heldout": old, "new_heldout": fresh, "v2": b["metrics"],
                     "bad_candidate": rejected, "bad_candidate_retention": assessment["after"]["old"],
                     "rollback_to": first.version, "active": versions.load().version}
        return consolidation, retention, fast.ledger.identity


def restart_check(encoder, state, isolated):
    archive = isolated/"cortex.sqlite3"
    with closing(Checkpoints(archive, encoder, readonly=True)) as weights:
        values = parameter_answer(encoder, weights, SECOND[0][1])
        check([f["value"] for f in values["findings"]] == [SECOND[0][2]], values)
        latest = weights.load()
    # Exercise the real rollback API on the detached copy, never the training database.
    with closing(Checkpoints(archive, encoder, values["identity"])) as replica:
        accepted = [v for v in replica.versions() if v["accepted"]]
        first, last = accepted
        check(last["parent"] == first["version"] and last["version"] == latest.version, accepted)
        replica.rollback(first["version"])
        earlier = replica.load()
        check(earlier.version == first["version"] and earlier.source_ids == set(range(1, len(FIRST)+1))
              and earlier.slot_lineage == first["slot_lineage"], "First version or sources differ")
        check(score(encoder, earlier.head, FIRST)["correct"] == len(FIRST), "Restored first answers differ")
        replica.rollback(last["version"])
    with closing(Checkpoints(archive, encoder, values["identity"], readonly=True)) as replica:
        restored = replica.load()
        check(restored.version == latest.version and restored.lineage == latest.lineage
              and restored.slot_lineage == latest.slot_lineage
              and parameter_answer(encoder, replica, SECOND[0][1]) == values, "Round trip differs")
    check(not (isolated/"episodes.sqlite3").exists(), "episode store created by parameter reader")
    with open_brain(state, encoder) as (fast, versions):
        fact = fast.ask("云舟站的代号是什么？")["findings"]
        assoc = fast.ask("阿岚可能喜欢什么类型的游戏？")["findings"]
        check(fact and fact[0]["value"] == FIRST[0][2], fact)
        check(any(f.get("rule") == "preference_and_membership" and f["value"] == "琥珀策略类"
                  for f in assoc), assoc)
        return {"pid": os.getpid(), "identity": fast.ledger.identity, "version": versions.load().version,
                "restored_fact": fact[0]["value"], "association_sources": assoc[0]["sources"],
                "without_episode_db": values["findings"][0]["value"],
                "detached_rollback": [{"version": snap.version, "source_ids": sorted(snap.source_ids)}
                                      for snap in (earlier, restored)]}


def run(args):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    encoder = FrozenBackbone(args.model_dir, args.device)
    if args.restore:
        print(json.dumps(restart_check(encoder, args.restore, args.restore.parent/"weights-only"),
                         ensure_ascii=False))
        return
    with tempfile.TemporaryDirectory(dir=args.temp_root, prefix="aca-six-") as folder:
        root = Path(folder)
        results = fast_experiments(encoder, root/"daily", args.fast_readout)
        state = root/"learning"
        trained, retained, identity = train_experiments(encoder, state, args.recipe, args.fast_readout)
        results["3_consolidation"], results["5_retention"] = trained, retained
        isolated = root/"weights-only"
        isolated.mkdir()
        with closing(sqlite3.connect(state/"cortex.sqlite3")) as src, \
             closing(sqlite3.connect(isolated/"cortex.sqlite3")) as dst:
            src.backup(dst)
        model_info = encoder.describe()
        del encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        command = [sys.executable, "-B", "-m", "experiments.acceptance", "--model-dir",
                   str(args.model_dir.resolve()), "--device", args.device, "--restore", str(state)]
        child = subprocess.run(command, check=True, stdout=subprocess.PIPE, encoding="utf-8",
                               cwd=Path(__file__).resolve().parents[1],
                               env={**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"})
        restart = json.loads(child.stdout)
        check(restart["identity"] == identity and restart["pid"] != os.getpid(), restart)
        results["6_restart"], results["backbone"] = restart, model_info
        print(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    configure_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get(
        "ACA_MODEL_DIR", ".models/qwen2.5-0.5b-instruct")))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--recipe", choices=RECIPES)
    parser.add_argument("--fast-readout", choices=FAST_METHODS)
    parser.add_argument("--temp-root", type=Path, default=None)
    parser.add_argument("--restore", type=Path, help=argparse.SUPPRESS)
    run(parser.parse_args())
