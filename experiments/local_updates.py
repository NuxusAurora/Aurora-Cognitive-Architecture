"""Matched full replay and local tensor updates for repeated corrections on stable keys."""
import argparse
import json
import os
from pathlib import Path
import statistics
import tempfile
import time

import torch

from brain.backbone import FrozenBackbone
from brain.consolidation import consolidate
from brain.domain import Question
from brain.runtime import open_brain, parameter_answer


NAMES = ("柳沄", "郭霁", "丁芦", "文澈", "任绡", "毛榆")
INITIAL = ("银牯号", "月鲸号", "海雁号", "铜杏号", "青棠号", "兰芽号")
CORRECTIONS = ("赤萤号", "杏星号", "棠月号", "澄碧号", "牧杉号", "雁丘号",
               "冰花号", "深汀号", "芦枫号", "银亭号", "岚沙号", "茉冬号")


def all_answers(encoder, store, expected):
    answers = []
    for subject, value in expected.items():
        result = parameter_answer(encoder, store, "", key=Question(subject, "代号"))
        labels = [(x["value"], x["positive"]) for x in result["findings"]]
        if labels != [(value, True)]:
            raise AssertionError((subject, value, labels))
        answers.append(labels[0])
    if parameter_answer(encoder, store, "", key=Question("新来者", "代号"))["findings"]:
        raise AssertionError("An unseen subject produced a value")
    return answers


def check_unchanged(previous, current, changed_subject):
    aligned = previous.extend(current.subjects, current.relations, current.labels)
    for k, v in current.state_dict().items():
        if k != "bindings" and not torch.equal(aligned.state_dict()[k], v):
            raise AssertionError(f"Local update changed {k}")
    keep = [i for i,s in enumerate(current.subjects) if s != changed_subject]
    if not torch.equal(aligned.bindings[keep], current.bindings[keep]):
        raise AssertionError("Local training changed another subject's numeric binding")


def arm(encoder, directory, mode, rounds):
    expected = dict(zip(NAMES, INITIAL))
    reports = []
    with open_brain(directory, encoder) as (fast, store):
        for i, (subject, value) in enumerate(expected.items()):
            fast.remember(f"{subject}的代号是{value}。", source=f"初次/{i}")
        init = consolidate(encoder, fast.ledger, store, recipe="typed_binding", update_mode=mode)
        if init["status"] != "promoted":
            raise AssertionError(init)
        revision_history = [init["active"]]
        for i, value in enumerate(CORRECTIONS[:rounds]):
            subject = NAMES[(5*i+2) % len(NAMES)]
            expected[subject] = value
            fast.remember(f"{subject}的代号是{value}。", source=f"修订/{i}", importance=0.2)
            prior = store.load()
            tick = time.perf_counter()
            result = consolidate(encoder, fast.ledger, store)
            duration = time.perf_counter()-tick
            if result["status"] != "promoted":
                raise AssertionError(result)
            current = store.load()
            if mode == "local":
                check_unchanged(prior.head, current.head, subject)
            all_answers(encoder, store, expected)
            metrics = result["metrics"]
            revision_history.append(result["active"])
            reports.append({"seconds": round(duration, 4), "mode": metrics["effective_update"],
                            "optimizer_elements": metrics["optimized_parameters"], "replay_cues": metrics["training_cues"],
                            "groups_updated": metrics["groups_updated"], "groups_evaluated": metrics["groups_evaluated"],
                            "before_nll": metrics["language_nll_before"], "after_nll": metrics["language_nll_after"]})
        store.rollback(revision_history[0])
        all_answers(encoder, store, dict(zip(NAMES, INITIAL)))
        store.rollback(revision_history[-1])
    with open_brain(directory, encoder) as (_, store):
        all_answers(encoder, store, expected)
        if store.load().update_mode != mode:
            raise AssertionError("Update policy failed to survive reopening")
    return {"rounds": reports, "correct_during_updates": [len(reports)*len(NAMES)] * 2,
            "completed_rounds": len(reports), "median_seconds": round(statistics.median(r["seconds"] for r in reports), 4),
            "total_replay_cues": sum(r["replay_cues"] for r in reports),
            "rollback_and_reopen": True, "unchanged_cells_bitwise_checked": mode == "local"}


if __name__ == "__main__":
    from brain.console import configure_output
    configure_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get(
        "ACA_MODEL_DIR", ".models/qwen2.5-0.5b-instruct")))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--rounds", type=int, default=12, choices=range(1,13))
    parser.add_argument("--temp-root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    enc = FrozenBackbone(args.model_dir, args.device)
    with tempfile.TemporaryDirectory(dir=args.temp_root, prefix="aca-local-values-") as tmp:
        results = {mode: arm(enc, Path(tmp) / mode, mode, args.rounds) for mode in ("full", "local")}
        print(json.dumps({"model": enc.describe(), **results}, ensure_ascii=False, indent=2))
