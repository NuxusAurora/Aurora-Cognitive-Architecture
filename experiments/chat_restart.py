"""Verify local chat memory from distinct OS processes through the public CLI."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def refresh_sources(state, args, original):
    import torch
    from brain.backbone import FrozenBackbone
    from brain.consolidation import consolidate
    from brain.runtime import ask, open_brain

    torch.set_num_threads(min(4, torch.get_num_threads()))
    encoder = FrozenBackbone(args.model_dir, args.device)
    with open_brain(state, encoder) as (fast, versions):
        for i in range(12):
            fast.remember("我喜欢星际争霸。", source=f"witness/{i}")
            if consolidate(encoder, fast.ledger, versions)["status"] != "evidence_updated":
                raise AssertionError("An unchanged value should reuse its numeric weights")
        fast.remember("我不喜欢星际争霸。", source="correction")
        fresh = fast.remember("我喜欢星际争霸。", source="reaffirmation")
        fast.weaken(fresh, 0)
        if ask(encoder, fast, versions, "我喜欢什么游戏？")["kind"] != "unknown":
            raise AssertionError("Superseded sources were cited for a new assertion")
        result = consolidate(encoder, fast.ledger, versions)
        numeric = versions.db.execute("SELECT count(*) FROM versions WHERE length(weight)>0").fetchone()[0]
        if numeric != 1 or result["status"] != "evidence_updated":
            raise AssertionError((numeric, result))
        return {"training": original, "support": fresh, "numeric_versions": numeric,
                "corroborations": 12, "active": result["active"]}


def run(args, root):
    def client(state, command, stdin=None, *, plain=False):
        result = subprocess.run([sys.executable, "-B", "main.py", "--state", str(state), "--device", args.device,
                                 "--model-dir", str(args.model_dir.resolve()), *command], input=stdin,
                                capture_output=True, encoding="utf-8", cwd=Path(__file__).resolve().parents[1],
                                env={**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"})
        if result.returncode:
            raise RuntimeError(f"Client exited {result.returncode}: {result.stderr.strip()}")
        if plain:
            return result.stdout
        return [json.loads(s) for s in result.stdout.splitlines()] if stdin is not None else json.loads(result.stdout)
    state = root / "shared"
    cmd = ["chat", "--jsonl", "--source", "conversation-experiment"]
    first = client(state, cmd, "我喜欢星际争霸。\n/退出\n")
    event = first[1]
    second = client(state, cmd, "我喜欢什么游戏？\n/退出\n")
    early = second[1]["result"]
    if (first[0]["session"] == second[0]["session"] or first[0]["identity"] != second[0]["identity"]
            or early["findings"][0]["value"] != "星际争霸" or early["evidence"][0]["source"] != event["source"]):
        raise AssertionError((first, second))
    new_identity = client(root / "other-identity", cmd, "我喜欢什么游戏？\n/退出\n")
    if new_identity[0]["identity"] == first[0]["identity"] or new_identity[1]["result"]["kind"] != "unknown":
        raise AssertionError(new_identity)
    version = client(state, ["consolidate", "--recipe", "typed_binding"])
    client(state, ["weaken", str(event["id"]), "--factor", "0"])
    third = client(state, cmd, "我喜欢什么游戏？\n/退出\n")
    late = third[1]["result"]
    if late["route"] != "cortex" or late["findings"][0]["training_sources"] != [event["id"]]:
        raise AssertionError(third)
    mode = client(state, ["fast-readout"])["fast_readout"]
    evidence = refresh_sources(state, args, event["id"])
    human = client(state, ["chat"], "我喜欢什么游戏？\n/退出\n", plain=True)
    if f"星际争霸（当前依据 #{evidence['support']}，训练来源 #{evidence['training']}）" not in human:
        raise AssertionError(human)
    return {"same_identity": True, "distinct_sessions": len({x[0]["session"] for x in (first, second, third)}),
            "other_identity": "unknown", "immediate_value": early["findings"][0]["value"],
            "source_round_trip": True, "after_fast_ablation": late["findings"][0]["value"],
            "read_route": late["route"], "checkpoint": version["active"], "fast_readout": mode,
            "reaffirmed_human_chat": evidence}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get(
        "ACA_MODEL_DIR", ".models/qwen2.5-0.5b-instruct")))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--temp-root", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.temp_root, prefix="aca-chat-") as tmp:
        print(json.dumps(run(args, Path(tmp)), ensure_ascii=False, indent=2))
