"""Replay the published question cohorts through ordinary chat, including sources and follow-ups."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from brain.console import configure_output
from brain.domain import parse_claim
from .question_roles import DIGESTS, material


def run(state, model_dir, device, suite):
    events = material(suite, "events")["events"]
    probes = material(suite, "probes")
    questions = probes["questions"]
    person = parse_claim(events[0]).subject
    followups = ["她的呼号是什么？", person, f"那{person}呢？", "驻地", "他的驻地呢？", "/取消"]
    lines = events + [text for _, text, _ in questions] + followups + ["/退出"]
    command = [sys.executable, "-B", "main.py", "--model-dir", str(model_dir.resolve()),
               "--device", device, "--state", str(state.resolve()), "chat", "--clarify", "--jsonl"]
    result = subprocess.run(command, input="\n".join(lines) + "\n", stdout=subprocess.PIPE,
                            encoding="utf-8", check=True, cwd=Path(__file__).resolve().parents[1],
                            env={**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"})
    header, *rows, end = [json.loads(line) for line in result.stdout.splitlines()]
    if header["event"] != "session" or end["event"] != "end" or len(rows) != len(lines) - 1:
        raise AssertionError("Expected a fresh session with one reply per line")
    receipts = {}
    for text, row in zip(events, rows[:len(events)], strict=True):
        if row["event"] != "stored":
            raise AssertionError((text, row))
        claim = parse_claim(text)
        receipts[claim.subject, claim.relation] = (claim.value, row["id"], row["source"])

    def check_answer(reply, subject, relation, value):
        answer = reply["result"]
        stored, event_id, source = receipts[subject, relation]
        facts = [(f["value"], f["positive"], f["sources"]) for f in answer["findings"]]
        evidence = [(e["id"], e["source"]) for e in answer["evidence"]]
        if (stored != value or facts != [(value, True, [event_id])] or evidence != [(event_id, source)]):
            raise AssertionError((subject, relation, reply))

    totals = Counter()
    for (group, text, idx), reply in zip(questions, rows[len(events):-len(followups)], strict=True):
        if group in {"ambiguous", "missing"} and reply["event"] != "clarify":
            raise AssertionError((text, reply))
        if idx is not None and probes["keys"][idx][2] is not None:
            check_answer(reply, *probes["keys"][idx])
            totals["correct_with_source"] += 1
        elif reply["event"] == "clarify":
            totals["clarified"] += 1
        elif reply["event"] == "query" and reply["result"]["kind"] == "unknown":
            totals["unknown"] += 1
        else:
            raise AssertionError((text, reply))
    tail = rows[-len(followups):]
    if [r["event"] for r in tail] != ["clarify", "query", "clarify", "query", "clarify", "cancelled"]:
        raise AssertionError(tail)
    for field, reply in zip(("代号", "驻地"), (tail[1], tail[3]), strict=True):
        check_answer(reply, person, field, receipts[person, field][0])
    return {"suite": suite, "questions": len(questions), **totals, "completed": 2, "cancelled": 1}


if __name__ == "__main__":
    configure_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get(
        "ACA_MODEL_DIR", ".models/qwen2.5-0.5b-instruct")))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--temp-root", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.temp_root, prefix="aca-chat-questions-") as tmp:
        for name in DIGESTS:
            print(json.dumps(run(Path(tmp) / name, args.model_dir, args.device, name)), flush=True)
