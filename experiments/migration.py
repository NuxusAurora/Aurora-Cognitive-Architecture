"""Cross-backbone migration study using two local pretrained models and fresh parameter-only readers."""
import argparse
from contextlib import closing
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

import torch

from brain.backbone import FrozenBackbone
from brain.console import configure_output
from brain.consolidation import consolidate
from brain.runtime import open_brain, parameter_answer


CASES = [
    ("有人问渔灯的代号，该怎么答？", {("白砚四号", True)}),
    ("梨湾使用哪个代号？", {("朝露七号", True)}),
    ("小珀偏爱哪些游戏？", {("浮岛棋", True), ("黛谷牌", False)}),
    ("浮岛棋归入哪一类别？", {("星盘策略类", True)}),
    ("过路信使使用哪个代号？", set()),
    ("梨湾的出生年份是什么？", set()),
]


def child(command, *, stdin=None):
    result = subprocess.run([sys.executable, "-B", *map(str, command)], input=stdin,
                            capture_output=True, encoding="utf-8", cwd=Path(__file__).resolve().parents[1],
                            env={**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"})
    if result.returncode:
        raise RuntimeError(f"Subprocess exited with {result.returncode}: {result.stderr.strip()}")
    return json.loads(result.stdout)


def snapshot(fast, versions, isolate):
    isolate.mkdir()
    with closing(sqlite3.connect(isolate / "cortex.sqlite3")) as archive:
        versions.db.backup(archive)
    usage = [tuple(row) for row in fast.ledger.db.execute(
        "SELECT id,hits,last_use,gain FROM synapses ORDER BY id")]
    return {"identity": fast.ledger.identity, "history": [asdict(e) for e in fast.ledger.history()],
            "usage": usage, "active": versions.load().version, "sources": sorted(versions.load().source_ids)}


def build(root, model, device, recipe):
    encoder = FrozenBackbone(model, device)
    with open_brain(root / "source", encoder) as (fast, store):
        for i, text in enumerate(("渔灯的代号是白砚四号。", "梨湾的代号是朝露七号。", "小珀喜欢浮岛棋。",
                                  "浮岛棋属于星盘策略类。", "小珀不喜欢黛谷牌。"), 1):
            fast.remember(text, source=f"迁移访谈/{i}")
        update = consolidate(encoder, fast.ledger, store, recipe=recipe)
        if update["status"] != "promoted":
            raise AssertionError(update)
        fast.remember("渔灯的代号是彤杉五号。", source="更正/6")
        fast.remember("渔灯的代号是石桥。", source="外部/7", origin="external")
        fast.remember("一次未验证的梦境。", source="模拟/8", origin="simulation", confidence=0.2)
        fast.weaken(1, 0.45)
        fast.ask("渔灯的代号是什么？")
        return snapshot(fast, store, root / "source-parameters"), encoder.describe()


def cold_score(model, device, archive, expected_identity):
    answers = child(["-m", "experiments.continual", "--model-dir", model, "--device", device,
                     "--predict", archive / "cortex.sqlite3"],
                    stdin=json.dumps([q for q, _ in CASES], ensure_ascii=False))
    if answers["identity"] != expected_identity or answers["zero_readout_answers"] != 0:
        raise AssertionError(answers)
    hits = [set(map(tuple, predictions)) == gold for (_, gold), predictions in zip(
        CASES, answers["predictions"], strict=True)]
    return {"known_exact": [sum(hits[:4]), 4], "unknown": [sum(hits[4:]), 2],
            "zero_readout_answers": answers["zero_readout_answers"], "hits": hits}


def study(root, source_model, target_model, device, recipe):
    before, source_info = build(root, source_model, device, recipe)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    migration = child(["main.py", "--state", root / "source", "--model-dir", target_model, "--device", device,
                       "migrate", "--to", root / "target"])
    encoder = FrozenBackbone(target_model, device)
    with open_brain(root / "target", encoder) as (fast, store):
        after = snapshot(fast, store, root / "target-parameters")
        for field in ("identity", "history", "usage", "sources"):
            if before[field] != after[field]:
                raise AssertionError(f"Migration changed {field}")
        now = fast.ask("渔灯的代号是什么？")["findings"][0]
        if (now["value"], now["sources"], now["supersedes"], now["unverified_conflicts"]) != (
                "彤杉五号", [6], [1], [7]):
            raise AssertionError(now)
        joined = fast.ask("小珀可能喜欢什么类型的游戏？")
        if not any(f.get("rule") == "preference_and_membership" and f["sources"] == [3, 4]
                   for f in joined["findings"]):
            raise AssertionError(joined)
        composition = parameter_answer(encoder, store, "小珀偏爱哪些游戏？", then="类别")
    target_info = encoder.describe()
    del fast, store, encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"recipe": recipe, "source_model": source_info, "target_model": target_info,
            "migration": migration, "history_equal": True, "usage_equal": True,
            "pending_fast_fact": now, "association_verified": True, "learned_composition": composition["findings"],
            "source_cold": cold_score(source_model, device, root / "source-parameters", before["identity"]),
            "target_cold": cold_score(target_model, device, root / "target-parameters", before["identity"])}


if __name__ == "__main__":
    configure_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-model", type=Path, required=True)
    parser.add_argument("--target-model", type=Path, required=True)
    parser.add_argument("--recipe", choices=["linear", "contrastive", "binding", "typed_binding"], default="binding")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--temp-root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    with tempfile.TemporaryDirectory(dir=args.temp_root, prefix="aca-cross-space-") as tmp:
        print(json.dumps(study(Path(tmp), args.source_model.resolve(), args.target_model.resolve(),
                               args.device, args.recipe), ensure_ascii=False, indent=2))
