"""Score first turns, clarification and topic changes on independent copies of a chat identity."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import torch

from brain.backbone import FrozenBackbone
from brain.console import configure_output
from brain.runtime import open_brain
from brain.session import ChatSession


DIGESTS = {
    "dev": "124f36fff4263fd11d86baa289815088edc5ab4536f7a1096c43ac32f9737367",
    "check": "8259c65e960cfbde1bbd17c4485af9f662191b33b62ae44f3b45940187a82ae3",
}
MINIMUM = {"preference": 5, "names": 4, "nested": 3, "unknown": 5, "fill": 4, "switch": 4}


def material(suite):
    path = Path(__file__).parent / "fixtures" / "chat-transfer" / f"{suite}.json"
    content = path.read_text(encoding="utf-8")
    if hashlib.sha256(content.encode()).hexdigest() != DIGESTS[suite]:
        raise ValueError(f"Chat transfer fixture changed: {suite}")
    return json.loads(content)


def seed_identity(directory, encoder, events):
    receipts = {}
    with open_brain(directory, encoder) as (fast, versions):
        writer = ChatSession(encoder, fast, versions, clarify=True)
        for index, (person, verb, value) in enumerate(events, 1):
            field = "喜欢" if verb == "不喜欢" else verb
            phrase = verb if field == "喜欢" else f"的{field}是"
            row = writer.handle(f"{person}{phrase}{value}。")
            if row["event"] != "stored" or row["id"] != index:
                raise AssertionError(row)
            receipts[index] = ((person, field, value, verb != "不喜欢"), row["source"])
    return receipts


def score_turn(reply, receipts, expected, *, clarification=None):
    """Score facts independently from their provenance. Missing facts are misses, not guesses."""
    result = reply.get("result", {})
    facts = Counter()
    cited = set()
    errors = set()
    for item in result.get("findings", []):
        fact = tuple(item.get(k) for k in ("subject", "relation", "value", "positive"))
        facts[fact] += 1
        ids = item.get("sources", [])
        if len(ids) != 1 or ids[0] not in receipts or receipts[ids[0]][0] != fact:
            errors.add("wrong_source")
        cited.update(ids)
    evidence = Counter((e["id"], e["source"]) for e in result.get("evidence", []))
    if evidence != Counter((i, receipts[i][1]) for i in cited if i in receipts):
        errors.add("wrong_source")
    gold = Counter(receipts[i][0] for i in expected)
    if facts - gold or result.get("experiences"):
        errors.add("wrong_fact")
    if clarification is not None:
        exact = (reply["event"] == "clarify" and bool(reply.get("message"))
                 and [reply.get("subject"), reply.get("relation")] == clarification)
    else:
        kind = "answer" if expected else "unknown"
        exact = (reply["event"] == "query" and result.get("kind") == kind
                 and facts == gold and cited == set(expected))
    return exact and not errors, errors


def play(session, ledger, text, receipts, expected, *, clarification=None):
    def hits():
        return {row["id"]: row["hits"] for row in ledger.factors(float("inf"))}

    before = hits()
    reply = session.handle(text)
    exact, errors = score_turn(reply, receipts, expected, clarification=clarification)
    after = hits()
    if before.keys() != after.keys() or reply["event"] == "stored":
        errors.add("write")
    if any(after[i] != before[i] and i not in expected for i in before.keys() & after.keys()):
        errors.add("unexpected_hit")
    summary = {"event": reply["event"], "errors": sorted(errors)}
    if reply["event"] == "clarify":
        summary["kept"] = [reply["subject"], reply["relation"]]
    if reply["event"] == "query":
        summary["returned"] = [f.get("sources") for f in reply["result"]["findings"]]
    return exact and not errors, summary


def run(directory, encoder, suite):
    cases = material(suite)
    seed = directory / "seed"
    receipts = seed_identity(seed, encoder, cases.pop("events"))
    groups, violations, misses = {}, Counter(), {}
    for group, prompts in cases.items():
        totals = groups[group] = Counter(questions=len(prompts))
        for number, case in enumerate(prompts, 1):
            # Only copy a closed database. No hits, pending slots or writes survive a case.
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                state = shutil.copytree(seed, Path(tmp) / "reader")
                with open_brain(state, encoder) as (fast, versions):
                    session = ChatSession(encoder, fast, versions, clarify=True)
                    turns = {}
                    if len(case) == 4:
                        ok, turns["first"] = play(session, fast.ledger, case[0], receipts, [],
                                                  clarification=case[1])
                        totals["clarified"] += ok
                    else:
                        ok = True
                    correct, turns["answer"] = play(session, fast.ledger, case[-2], receipts, case[-1])
                    totals["final" if len(case) == 4 else "first"] += correct
                    totals["exact"] += ok and correct
                    if not (ok and correct):
                        misses[f"{group}/{number}"] = turns
                    for turn in turns.values():
                        violations.update(turn["errors"])
    checks = {name: groups[name]["exact"] >= minimum for name, minimum in MINIMUM.items()}
    checks["no_violations"] = not violations
    return {"suite": suite, "fixture_sha256": DIGESTS[suite], "model": encoder.signature,
            "groups": groups, "violations": violations, "misses": misses, "checks": checks}


if __name__ == "__main__":
    configure_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get(
        "ACA_MODEL_DIR", ".models/qwen2.5-0.5b-instruct")))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--suite", choices=DIGESTS, required=True)
    parser.add_argument("--temp-root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with tempfile.TemporaryDirectory(dir=args.temp_root, prefix="aca-chat-transfer-") as root:
        result = run(Path(root), FrozenBackbone(args.model_dir, args.device), args.suite)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if not all(result["checks"].values()):
            raise SystemExit(1)
