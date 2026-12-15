"""Compare old rules and learned choices on the predeclared, authored development conversations."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import shutil
import tempfile
from unittest.mock import patch
from uuid import UUID

import torch

from brain.episodic import EpisodeEncoder
from brain.meaning_feedback import MIN_SCORE, LearnedMeanings, active_signals
from brain.meaning_signal import Signal, expression
from brain.meaning_session import MeaningSession
from brain.personal_session import PersonalSession
from brain.progress import Progress
from brain.service_records import Change
from brain.service_store import ServiceStore
from .meaning_material import DEMONSTRATIONS, EQUIVALENCES, FOILS, NOVEL


QUESTION = "什么是递归？"
CORE = "递归是函数调用自身。必须有终止条件。"
FULL = CORE + "例如，阶乘可以递归计算。"
EXPECTED = {"brief": CORE, "detail": FULL, "status": "已测登录。重启还没测。",
            "next": "先测试重启，这项还没测。"}
SEED = 82391


def teach(path):
    store = ServiceStore(path, "synthetic-demonstrations")
    with patch("brain.service_store.uuid4", return_value=UUID(int=449)):
        store.start()
    signals = [Signal(t, key) for key, texts in DEMONSTRATIONS.items() for t in texts]
    signals.extend(Signal(a, partner=b) for a, b in EQUIVALENCES)
    changes = (Change("progress", "", Progress("登录", "重启", False).pack()),
               *(s.change(store.identity) for s in signals))
    entry = store.submit(store.view(), "synthetic demonstration batch", 1000, occurred=1000, changes=changes)
    return entry["after"]


def totals(rows, *, reference=None):
    counts = Counter()
    for i, (wanted, choice) in enumerate(rows):
        if wanted == "other":
            counts["foils"] += 1
            counts["false_candidates"] += choice is not None
        else:
            counts["n"] += 1
            counts["correct"] += wanted == choice
            counts["wrong"] += choice is not None and choice != wanted
            counts["abstain"] += choice is None
            if reference is not None:
                if reference[i][0] != wanted:
                    raise AssertionError("mismatched evaluation")
                counts["gain"] += choice == wanted and reference[i][1] != wanted
                counts["loss"] += choice != wanted and reference[i][1] == wanted
    return dict(counts)


def exercise(session, text, *, force=False):
    """Always preview the selected action to score its effect, even if the selection is wrong."""
    session.handle("/取消")
    reply = session.handle(("/理解 " if force else "") + text)
    offered = reply["event"] == "proposal"
    if offered:
        candidate = reply["decision"]["action"]
        reply = session.handle("/采用")
    if reply["event"] == "temporary":
        reply = session.handle(QUESTION)
        if reply.get("decision", {}).get("reason") != "one_turn":
            raise AssertionError("style selection did not reach the renderer")
    if reply["event"] in ("memory_error", "gpt_error", "learned", "undone", "forgotten"):
        raise AssertionError(reply)
    action = reply.get("decision", {}).get("action")
    choice = action if action in EXPECTED and reply["message"] == EXPECTED[action] else None
    if offered and candidate != choice:
        raise AssertionError((candidate, reply))
    return choice, offered


def breakdown(heads, cases, results):
    """Separate reproduction, taught pair endpoints, and entirely unlabelled test strings."""
    paired = heads["paired"]
    endpoints = {expression(b): paired.confirmed[expression(a)] for a, b in EQUIVALENCES}
    groups = {"demonstrated": paired.confirmed, "pair_endpoint": endpoints}
    report = {}
    for name, targets in groups.items():
        decisions = [paired.predict(t) for t in targets]
        report[name] = {**totals(list(zip(targets.values(), (p.action for p in decisions)))),
                        "direct": sum(p.direct for p in decisions)}
    for name, match in (("contains_endpoint", True), ("other_novel", False)):
        indices = [i for i, (text, target) in enumerate(cases)
                   if target != "other" and any(end in expression(text) for end in endpoints) == match]
        base = [results["labels"][i] for i in indices]
        report[name] = {key: totals([results[key][i] for i in indices], reference=base)
                        for key in ("nearest", "labels", "paired", "learned", "chat")}
    return report


def run(root, encoder, *, details=False):
    train = root / "train" / "memory"
    version = teach(train)
    evaluate = root / "eval" / "memory"
    evaluate.parent.mkdir()
    shutil.copyfile(train, evaluate)
    store = ServiceStore(evaluate, "evaluation", read_only=True)
    store.start()
    profile = store.view().profile
    signals, conflicts = active_signals(profile)
    if conflicts:
        raise AssertionError("unexpected material conflict")
    labels = [(n, s) for n, s in signals if s.action]
    shuffled = [s.action for n, s in labels]
    random.Random(SEED).shuffle(shuffled)
    mixed = [(n, replace(s, action=y)) for (n, s), y in zip(labels, shuffled)]
    mixed.extend((n, s) for n, s in signals if s.partner)
    cases = [(v, key) for key, vs in NOVEL.items() for v in vs] + [(v, "other") for v in FOILS]
    questions = {expression(t) for t, key in cases}
    known = {term for _, s in signals for term in (s.text, s.partner) if term}
    if len(questions) != len(cases) or questions & known:
        raise AssertionError("overlapping evaluation expressions")

    def fixed(question):
        return FULL

    rules = PersonalSession(store, local_answers=fixed)
    session = MeaningSession(store, encoder, local_answers=fixed)
    heads = {k: LearnedMeanings(encoder, rows, {}) for k, rows in
             (("labels", labels), ("paired", signals), ("scrambled", mixed))}
    bank = heads["labels"].head.rows
    ungated = LearnedMeanings(encoder, signals, {})
    ungated.cutoff = MIN_SCORE
    results = defaultdict(list)
    effects = {}
    for t, wanted in cases:
        expected = heads["labels"].confirmed.get(expression(t))
        results["exact"].append((wanted, expected if expected != "other" else None))
        vector = encoder.encode([expression(t)]).double()
        neighbor = labels[int((vector @ bank.T).argmax())][1].action
        results["nearest"].append((wanted, neighbor if neighbor != "other" else None))
        results["fixed"].append((wanted, ungated.predict(t).action))
        for name, head in heads.items():
            decision = head.predict(t)
            best = max(decision.scores, key=decision.scores.get)
            results[name].append((wanted, best if best != "other" else None))
        for name, client in (("rules", rules), ("chat", session), ("learned", session)):
            actual, offered = exercise(client, t, force=name == "learned")
            results[name].append((wanted, actual))
            if name != "rules":
                results[name + "_initial"].append((wanted, None if offered else actual))
            if name == "learned":
                pred = heads["paired"].predict(t)
                if actual != pred.action or actual and not offered:
                    raise AssertionError((actual, pred, t))
                effects[t] = {"expected": wanted, "candidate": actual, "reason": pred.reason}
                if details:
                    effects[t]["chat"] = results["chat"][-1][1]

    # This second analysis uses one half of the development foils as negative feedback.
    # Score the untouched half only and swap folds. Repeated positive cases are kept separate.
    corrections = []
    for offset in (0, 1):
        extra = [(profile.sequence + i + 1, Signal(expression(v), "other"))
                 for i, v in enumerate(FOILS[offset::2])]
        updated = LearnedMeanings(encoder, signals + extra, {})
        probe = [(t, y) for t, y in cases if y != "other" or t in FOILS[1 - offset::2]]
        base = [(y, effects[t]["candidate"]) for t, y in probe]
        corrected = [(y, updated.predict(t).action) for t, y in probe]
        corrections.append({"trained_parity": offset, "before": totals(base),
                            "after": totals(corrected, reference=base)})
    for path in (train, evaluate):
        if hashlib.sha256(path.read_bytes()).hexdigest() != version:
            raise AssertionError("evaluation changed a weight file")
    if store.history.exists():
        raise AssertionError("evaluation created history")
    per_action = {key: totals([row for row in results["learned"] if row[0] == key]) for key in EXPECTED}
    return {"encoder": encoder.signature, "sha256": version, "bytes": evaluate.stat().st_size,
            "signals": len(signals), "paired_endpoints": len(EQUIVALENCES), "min_score": heads["paired"].cutoff,
            "comparison": {key: totals(rows, reference=results["rules"]) for key, rows in results.items()},
            "breakdown": breakdown(heads, cases, results),
            "per_action": per_action, "corrections": corrections, "cases": effects}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    args = parser.parse_args()
    torch.set_num_threads(1)
    encoder = EpisodeEncoder()
    if args.model_dir:
        from brain.backbone import FrozenBackbone
        from brain.meaning_encoder import ContextEncoder
        encoder = ContextEncoder(FrozenBackbone(args.model_dir, args.device))
    with tempfile.TemporaryDirectory() as directory:
        print(json.dumps(run(Path(directory), encoder), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
