"""Replay a known Zoo failure, then add one witness. Creates a new demo directory."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from brain.evidence_explanation import explain_evidence
from brain.live_session import LearningSession
from brain.live_weights import LiveWeights
from .concept_cold import cold_answers, isolated_fit
from .concept_transfer import check
from .evidence_external import material
from .experience_external import _DIGEST


QUESTION = "《新物种》有产卵、哺乳，可能属于哪几类？"


def statements(rows, folds, rename):
    train = {name: {rename.get(f, f) for f in row} for name, row in rows.items() if folds[name] != 0}
    vocabulary = set().union(*train.values())
    lines = []
    for name, row in train.items():
        for marker, terms in (("的", row), ("确认不支持", vocabulary - row)):
            ordered = sorted(terms)
            for i in range(0, len(ordered), 16):
                lines.append(f"我测试了《{name}》{marker}{'、'.join(ordered[i:i+16])}")
    return lines, ["我测试了《鸭嘴兽》的产卵、哺乳"]


def stage(root, name, lines):
    folder = root / name
    source = root / "source" / "memory.safetensors"
    session = LearningSession(LiveWeights(source, "UCI Zoo / illustrative replay"))
    text = "。".join(lines)
    written = session.handle(text)
    check(written["event"] == "learned", written)
    trainer = folder / "input" / source.name
    trainer.parent.mkdir(parents=True)
    trainer.write_bytes(source.read_bytes())
    (folder / "statements.txt").write_text(text, encoding="utf-8")
    snapshot = folder / "read" / "network.safetensors"
    report = isolated_fit(trainer, snapshot, evidence=True, corroborate=True)
    check(report["status"] == "published" and report["source_sha256"] == written["after"], report)
    answer, = cold_answers(snapshot, [QUESTION], evidence=True)
    details = explain_evidence(snapshot, QUESTION)
    check(details["answer"] == answer and source.read_bytes() == trainer.read_bytes(), "changed result or memory")
    print(json.dumps({"stage": name, "question": QUESTION, "answer": answer,
                      "pair": details["decision"]["pairs"][0], "fit": report},
                     ensure_ascii=False, allow_nan=False), flush=True)
    return answer, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="原版 zoo.data")
    parser.add_argument("output", type=Path, help="新建目录，保存两轮输入、来源与权重")
    args = parser.parse_args()
    raw = args.file.read_bytes()
    if sha256(raw).hexdigest() != _DIGEST:
        parser.error("zoo.data 与原始数据摘要不符。")
    torch.set_num_threads(1)
    records = [r.split(",") for r in raw.decode("ascii").splitlines()]
    rows, _, folds, _ = material(records)
    # Recover the original two column identities in the evaluator only.
    names = list(rows)
    rename = {}
    for index, label in ((3, "产卵"), (4, "哺乳")):
        token, = [f for f in set().union(*rows.values())
                  if all((f in rows[n]) == (r[index] == "1") for n, r in zip(names, records))]
        rename[token] = label
    witness, = [n for n in names if set(rename) <= rows[n]]
    check(folds[witness] == 0 and records[names.index(witness)][0] == "platypus", "unexpected exception")
    before, after = statements(rows, folds, rename)
    args.output.mkdir(parents=True, exist_ok=False)
    first, old = stage(args.output, "before", before)
    second, new = stage(args.output, "after", after)
    check(old["checked_absences"] == new["checked_absences"], "prior checks changed")
    check(first["evidence_state"] == "exclusive" and second["evidence_state"] == "supported",
          "did not reproduce the two decisions")


if __name__ == "__main__":
    main()
